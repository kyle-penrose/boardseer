"""Drafts labels for new training pictures, so nobody has to click corners.

Usage: python training/teach.py [sheet folder]     writes training-data/pictures/labels.json

It looks for cards at several zoom levels, asks the matcher for the likeliest names, and
slides each candidate's clean picture over the photo until it lines up. A good fit proves
the name and gives exact corners. Everything else that might be a card is marked "unsure",
so training ignores that spot instead of learning something false.
Labels already marked "checked" are left alone.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import check  # noqa: F401  (first, so its thread limit applies)
from check import CACHE, find, flatten

import cv2
import numpy as np
import torch

from collect import ABOUT, PICTURES
from train_finder import Finder
from train_matcher import H, W, Matcher, embed_all

LABELS = PICTURES / "labels.json"
EDGE = 0.2           # how much to look at around the card when lining it up
FITS, LEAD = 0.88, 0.08   # how well it has to fit, and how much better than unrelated cards


def area(q):
    return cv2.contourArea(np.float32(q))


def align(image, corners, reference):
    """Slide a clean card (upright, W by H) over the photo. Returns how well it fits, and the exact corners."""
    mx, my = round(W * EDGE), round(H * EDGE)
    frame = np.float32([[mx, my], [mx + W, my], [mx + W, my + H], [mx, my + H]])
    to_patch = cv2.getPerspectiveTransform(np.float32(corners), frame)
    size = (W + 2 * mx, H + 2 * my)
    shrink = np.sqrt(area(corners) / (W * H))
    source = cv2.GaussianBlur(image, (0, 0), 0.4 * shrink) if shrink > 1.5 else image
    patch = cv2.cvtColor(cv2.warpPerspective(source, to_patch, size), cv2.COLOR_BGR2GRAY)
    clean = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    soft = max(1.0, 0.6 / max(shrink, 0.2))   # a far-away card is blurry, so blur the clean one as much
    clean, patch = cv2.GaussianBlur(clean, (0, 0), soft), cv2.GaussianBlur(patch, (0, 0), 1.0)
    warp = np.float32([[1, 0, mx], [0, 1, my], [0, 0, 1]])
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    try:
        for blur in (9, 3):
            fit, warp = cv2.findTransformECC(clean, patch, warp, cv2.MOTION_HOMOGRAPHY, stop, None, blur)
    except cv2.error:   # it slid away: not this card
        return 0.0, None
    card = np.float32([[0, 0], [W, 0], [W, H], [0, H]]).reshape(-1, 1, 2)
    exact = cv2.perspectiveTransform(cv2.perspectiveTransform(card, warp), np.linalg.inv(to_patch)).reshape(4, 2)
    moved = np.linalg.norm(exact - np.float32(corners), axis=1).max() / np.sqrt(area(corners))
    return (fit, exact) if moved < 0.35 and cv2.isContourConvex(exact) else (0.0, None)


def overlap(a, b):
    shared = cv2.intersectConvexConvex(np.float32(a), np.float32(b))[0]
    return shared / max(1.0, min(area(a), area(b)))


class Namer:
    def __init__(self):
        self.faces = json.loads((CACHE / "cards.json").read_text(encoding="utf-8"))
        self.titles = np.array([f["name"] for f in self.faces])
        self.cards = np.load(CACHE / "cards.npy", mmap_mode="r")
        self.matcher = Matcher(False).cuda()
        self.matcher.load_state_dict(torch.load(CACHE / "matcher.pt"))
        self.index = torch.cat([embed_all(self.matcher, torch.from_numpy(self.cards[i:i + 4096].copy()).cuda()) for i in range(0, len(self.cards), 4096)])
        self.matcher.eval()
        self.decoys = np.random.default_rng(0).choice(len(self.cards), 6, replace=False)

    def name(self, image, corners, told=None):
        """The best-fitting card here: (fit, lead over unrelated cards, exact corners, face number)."""
        corners, tries = np.float32(corners), []
        for turn in (0, 1):   # flatten() also covers each of these upside down
            score = self.matcher(flatten(image, np.roll(corners, -turn, 0))).float() @ self.index.T
            for k in (0, 1):
                s = score[k]
                if told:
                    s = torch.where(torch.from_numpy(self.titles == told).cuda(), s, -1)
                top = s.topk(4 if told else 3)
                tries += [(v, i, (turn + 2 * k) % 4) for v, i in zip(top.values.tolist(), top.indices.tolist()) if v > -1]
        best = (0.0, 0.0, None, None)
        for _, face, way in sorted(tries, reverse=True)[:8]:
            turned = np.roll(corners, -way, 0)
            fit, exact = align(image, turned, self.cards[face])
            if fit > best[0]:
                best = (fit, way, exact, face)
        if best[2] is None:
            return best
        others = max(align(image, np.roll(corners, -best[1], 0), self.cards[d])[0] for d in self.decoys)
        return best[0], best[0] - others, best[2], best[3]


def candidates(finder, image):
    """Every spot that might be a card, looking at the whole picture and closer up."""
    found = []
    for zoom in (1, 2, 3):
        for score, q in find(finder, image, 0.15, zoom):
            same = [f for f in found if np.linalg.norm(f[1].mean(0) - q.mean(0)) < 0.3 * np.sqrt(min(area(f[1]), area(q)))]
            if not same:
                found.append((score, q))
            elif score > max(f[0] for f in same):
                found = [f for f in found if not any(f is s for s in same)] + [(score, q)]
    return sorted(found, key=lambda f: -f[0])


def draft(finder, namer, image, about):
    """One picture's labels."""
    wrong = about.get("mistake")
    flagged = next((t for t in about["tracks"] if wrong and t["id"] == wrong["track"]), None)
    nots = [flagged["corners"]] if flagged and wrong["type"] == "not a card" else []
    spots = [(t["sure"], np.float32(t["corners"])) for t in about["tracks"]] + candidates(finder, image)
    cards, unsure = [], []
    if flagged and wrong["type"] == "wrong" and wrong["name"]:   # the user said what this is
        fit, _, exact, face = namer.name(image, flagged["corners"], wrong["name"])
        if exact is not None and fit > 0.6:
            cards.append({"name": wrong["name"], "face": int(face), "corners": exact, "fit": fit})
    for score, q in spots:
        if area(q) < 300 or any(overlap(q, n) > 0.7 for n in nots):
            continue
        if any(overlap(q, c["corners"]) > 0.7 and area(q) < 2 * area(c["corners"]) for c in cards):
            continue
        fit, lead, exact, face = namer.name(image, q)
        if fit > FITS and lead > LEAD:
            if not any(overlap(exact, c["corners"]) > 0.7 for c in cards):
                cards.append({"name": str(namer.titles[face]), "face": int(face), "corners": exact, "fit": fit})
        else:
            unsure.append(q)
    unsure = [u for i, u in enumerate(unsure) if all(overlap(u, c["corners"]) < 0.7 for c in cards) and all(overlap(u, v) < 0.7 for v in unsure[:i])]
    plain = lambda q: [[round(float(x), 1), round(float(y), 1)] for x, y in q]
    return {"width": image.shape[1], "height": image.shape[0],
            "cards": [{**c, "corners": plain(c["corners"]), "fit": round(float(c["fit"]), 3)} for c in cards],
            "not": [plain(q) for q in nots], "unsure": [plain(q) for q in unsure], "checked": False}


def draw(image, entry, tap=None):
    image = image.copy()
    for group, color in ((entry.get("unsure", []), (255, 0, 255)), (entry.get("not", []), (0, 0, 255))):
        for i, q in enumerate(group):
            cv2.polylines(image, [np.int32(q)], True, color, 4)
            cv2.putText(image, str(i), tuple(int(v) for v in np.mean(q, 0)), 0, 1.2, color, 4)
    for i, c in enumerate(entry["cards"]):
        q = np.int32(c["corners"])
        cv2.polylines(image, [q], True, (255, 255, 0), 3)
        cv2.line(image, tuple(map(int, q[0])), tuple(map(int, q[1])), (0, 255, 255), 7)
        at = tuple(int(v) for v in np.mean(c["corners"], 0) - [90, 0])
        for color, width in (((0, 0, 0), 8), ((255, 255, 255), 2)):
            cv2.putText(image, f"{i} {c['name']} {c.get('fit', 0):.2f}", at, 0, 0.9, color, width)
    if tap:
        cv2.drawMarker(image, tuple(tap), (0, 0, 255), 0, 90, 8)
    return image


def main():
    labels = json.loads(LABELS.read_text(encoding="utf-8")) if LABELS.exists() else {}
    finder, namer = Finder(False).cuda().eval(), Namer()
    finder.load_state_dict(torch.load(CACHE / "finder.pt"))
    @torch.no_grad()
    def work(path):
        image, about = cv2.imread(str(path)), json.loads((ABOUT / f"{path.stem}.json").read_text(encoding="utf-8"))
        if image.mean() < 12:
            return path, None
        entry = draft(finder, namer, image, about)
        if len(sys.argv) > 1:
            cv2.imwrite(f"{sys.argv[1]}/{path.stem}.jpg", draw(image, entry, about.get("mistake", {}).get("at")))
        return path, entry

    new = [p for p in sorted(PICTURES.glob("*.jpg")) if not labels.get(p.name, {}).get("checked")]
    with ThreadPoolExecutor(6) as pool:
        for path, entry in pool.map(work, new):
            if not entry:
                print(path.name, "too dark, skipped")
                labels.pop(path.name, None)
                continue
            labels[path.name] = entry
            print(path.name, [(c["name"], c["fit"]) for c in entry["cards"]], f"| not: {len(entry['not'])} unsure: {len(entry['unsure'])}", flush=True)
    temp = LABELS.with_suffix(".tmp")
    temp.write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")
    temp.replace(LABELS)


if __name__ == "__main__":
    with torch.no_grad():
        main()
