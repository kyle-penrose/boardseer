"""Is the new version better? Measures weights side by side on the same pictures.

Usage: python training/compare.py now new      (reads cache/finder.pt and cache/finder-new.pt, and the matchers)
       python training/compare.py now          (just today's version)

Real pictures marked "hold" were never trained on. Those decide. Everything else is there to
catch something getting worse.
"""
import json
import pickle
import random
import sys
import time

import check  # noqa: F401
from check import CACHE, TEST, find, flatten

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pack import room
from real import DATA, entries
from train_finder import Finder, develop
from train_matcher import H, W, Matcher, blur, embed_all, glare, load

SHOW = 0.5                       # the app's cut-offs
SCORE, MARGIN = 0.55, 0.08


class Version:
    def __init__(self, name, packed, names):
        end = "" if name == "now" else f"-{name}"
        pick = lambda kind: CACHE / f"{kind}{end}.pt" if (CACHE / f"{kind}{end}.pt").exists() else CACHE / f"{kind}.pt"
        self.finder, self.matcher, self.names = Finder(False).cuda().eval(), Matcher(False).cuda(), names
        self.finder.load_state_dict(torch.load(pick("finder"))), self.matcher.load_state_dict(torch.load(pick("matcher")))
        self.index = torch.cat([embed_all(self.matcher, torch.from_numpy(packed[i:i + 4096].copy()).cuda()) for i in range(0, len(packed), 4096)])
        self.matcher.eval()

    def name(self, vectors):
        """Name number, score and lead, for the best of the given ways up."""
        s = vectors.float() @ self.index.T
        top, at = s.max(1)
        s[self.names[None] == self.names[at][:, None]] = -1
        k = top.argmax()
        return self.names[at[k]].item(), top[k].item(), (top[k] - s[k].max()).item()


def real(version, lookup, pictures, zoom=1):
    """Cards found, outlines on things that are not cards, and names, one look each."""
    cards = found = phantoms = right = wrong = 0
    for image, entry in pictures:
        seen = find(version.finder, image, SHOW, zoom)
        size = lambda q: np.sqrt(cv2.contourArea(np.float32(q)))
        near = lambda q, c, k: np.linalg.norm(q.mean(0) - np.float32(c).mean(0)) < k * size(c)
        for card in entry["cards"]:
            cards += 1
            best = min((q for _, q in seen if near(q, card["corners"], 0.3) and 0.6 < size(q) / size(card["corners"]) < 1.6),
                       key=lambda q: np.linalg.norm(q.mean(0) - np.float32(card["corners"]).mean(0)), default=None)
            if best is None:
                continue
            found += 1
            name, score, lead = version.name(version.matcher(flatten(image, best)))
            if card["name"] and score > SCORE and lead > MARGIN:
                right, wrong = right + (name == lookup.get(card["name"])), wrong + (name != lookup.get(card["name"]))
        known = [c["corners"] for c in entry["cards"]] + entry.get("unsure", [])
        phantoms += sum(not any(near(q, c, 0.5) for c in known) for _, q in seen)
    return f"found {found}/{cards}  outlines on nothing {phantoms}  named right {right}, wrong {wrong}"


def views(path, rng, n):
    """What a phone would see, standing in a room with no cards."""
    a = room(path)
    h, w = a.shape[:2]
    for _ in range(n):
        yaw, pitch, f = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(5, 65)), rng.uniform(480, 700)
        x, y = np.meshgrid(np.arange(384) - 192, np.arange(672) - 336)
        d = np.stack([x, y, np.full_like(x, f)], -1).astype(np.float64)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        up, ahead = d[..., 1] * np.cos(pitch) + d[..., 2] * np.sin(pitch), d[..., 2] * np.cos(pitch) - d[..., 1] * np.sin(pitch)
        yield cv2.remap(a, np.float32(((np.arctan2(d[..., 0], ahead) + yaw) / (2 * np.pi) % 1) * (w - 1)),
                        np.float32((np.arcsin(np.clip(up, -1, 1)) / np.pi + .5) * (h - 1)), cv2.INTER_LINEAR)


def made_up(finder, folder):
    """Share of cards found in held-back made-up scenes."""
    torch.manual_seed(0), random.seed(0), np.random.seed(0)
    hits = total = 0
    for file in sorted((CACHE / folder).glob("*.pkl")):
        for jpeg, quads, seen in pickle.loads(file.read_bytes()):
            x = torch.from_numpy(cv2.imdecode(jpeg, 1)[..., ::-1].copy()).cuda().permute(2, 0, 1)[None].float() / 255
            score = finder(develop(x))[0, 0].sigmoid().cpu()
            for q, s in zip(quads, seen):
                c, side = q.mean(0), np.sqrt(cv2.contourArea(q))
                if s > .6 and 16 < c[0] < 496 and 16 < c[1] < 496 and side > 14:
                    r, y, x0 = int(max(1, side * .05)), int(c[1] / 4), int(c[0] / 4)
                    hits += score[max(0, y - r):y + r + 1, max(0, x0 - r):x0 + r + 1].max().item() > SHOW
                    total += 1
    return f"{hits / total:.1%} of {total}" if total else "no scenes"


def shiny(version, packed, amount):
    """Names a card through glare, one look."""
    pick = np.sort(np.random.default_rng(5).choice(len(packed), 1024, False))
    clean, right = torch.from_numpy(packed[pick].copy()).cuda(), 0
    torch.manual_seed(3), np.random.seed(3)
    for i in range(0, 1024, 256):
        x = (blur(load(clean, slice(i, i + 256)), .8) * .8 + glare(256, amount)).clamp(0, 1)
        q = version.matcher((x + torch.randn_like(x) * .02).clamp(0, 1)).float()
        truth = version.names[torch.from_numpy(pick[i:i + 256]).cuda()]
        right += (version.names[(q @ version.index.T).argmax(1)] == truth).sum().item()
    return f"{right / 1024:.1%}"


def main():
    faces = json.loads((CACHE / "cards.json").read_text(encoding="utf-8"))
    lookup = {n: i for i, n in enumerate(sorted({f["name"] for f in faces}))}
    names = torch.tensor([lookup[f["name"]] for f in faces], device="cuda")
    packed = np.load(CACHE / "cards.npy", mmap_mode="r")
    read = lambda hold: [(cv2.imread(str(p)), e) for p, e, _ in entries(hold)]
    held, used = read(True), read(False)
    desk = [(cv2.imread(str(TEST / f)), e) for f, e in json.loads((TEST / "labels.json").read_text(encoding="utf-8")).items()] if (TEST / "labels.json").exists() else []
    rng = np.random.default_rng(1)
    empty = [v for p in sorted((CACHE / "unseen" / "hdris").iterdir()) for v in views(p, rng, 2)]
    rows = {}
    for name in sys.argv[1:] or ["now"]:
        v, start = Version(name, packed, names), time.time()
        put = lambda what, value: rows.setdefault(what, []).append(value)
        put(f"HELD-BACK REAL PICTURES ({len(held)})", real(v, lookup, held))
        put("   same, if the phone looked at 2x detail", real(v, lookup, held, 2))
        put(f"real pictures used for training ({len(used)})", real(v, lookup, used))
        put("   same, at 2x detail", real(v, lookup, used, 2))
        put(f"desk pictures ({len(desk)})", real(v, lookup, desk))
        put(f"outlines in {len(empty)} pictures of rooms without cards", str(sum(len(find(v.finder, e, SHOW)) for e in empty)))
        put("made-up scenes, cards found", made_up(v.finder, "holdout"))
        put("made-up scenes at low angles, cards found", made_up(v.finder, "holdout-low"))
        put("named through moderate / harsh glare", f"{shiny(v, packed, .6)} / {shiny(v, packed, 1.8)}")
        print(f"{name}: measured in {time.time() - start:.0f}s", flush=True)
    for what, values in rows.items():
        print(what)
        for name, value in zip(sys.argv[1:] or ["now"], values):
            print(f"      {name:4} {value}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
