"""Measures the whole chain: find the cards in a picture, flatten them, name them.

Usage: python training/check.py [picture for the outlines]

Uses the labelled pictures in test-images, which are never trained on, and made-up
photos of cards to see how sure the matcher has to be before its answer can be trusted.
"""
import json
import sys

from train_finder import SIZE, STRIDE, Finder

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from train_matcher import CACHE, H, W, Matcher, embed_all, load, photograph

TEST = CACHE.parent / "test-images"


def find(model, image, least=0.3, zoom=1):
    """Corners of every card, from the card's own top-left, in pixels of the image.
    A zoom of 2 looks at twice the detail the phone uses."""
    h, w = (672 * zoom, 384 * zoom) if image.shape[0] > image.shape[1] else (384 * zoom, 672 * zoom)
    small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    out = model(torch.from_numpy(small[..., ::-1].copy()).cuda().permute(2, 0, 1)[None].float() / 255)[0].cpu()
    score, found = out[0].sigmoid(), []
    ys, xs = torch.where((score == F.max_pool2d(score[None], 3, 1, 1)[0]) & (score > least))
    for y, x in sorted(zip(ys.tolist(), xs.tolist()), key=lambda p: -score[p]):
        q = out[1:9, y, x].view(4, 2).numpy() + (np.array([x, y]) + 0.5) * STRIDE
        q = np.roll(q, -int(out[9:13, y, x].argmax()), 0)
        if all(np.linalg.norm(q.mean(0) - f[1].mean(0)) > 0.3 * np.sqrt(cv2.contourArea(np.float32(q))) for f in found):
            found.append((score[y, x].item(), q))
    return [(s, np.float32(q * [image.shape[1] / w, image.shape[0] / h])) for s, q in found]


def flatten(image, corners, width=None):
    """Cut out one card, both ways up. A width shrinks it first, as if from further away."""
    m = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[0, 0], [2 * W, 0], [2 * W, 2 * H], [0, 2 * H]]))
    card = cv2.warpPerspective(image, m, (2 * W, 2 * H), borderMode=cv2.BORDER_REPLICATE)
    if width:
        card = cv2.resize(card, (width, round(width * H / W)), interpolation=cv2.INTER_AREA)
    ways = [cv2.resize(np.rot90(card, k), (W, H), interpolation=cv2.INTER_AREA) for k in (0, 2)]
    return torch.from_numpy(np.stack(ways)[..., ::-1].copy()).cuda().permute(0, 3, 1, 2).float() / 255


def main():
    faces = json.loads((CACHE / "cards.json").read_text(encoding="utf-8"))
    titles = np.array([f["name"] for f in faces])
    lookup = {n: i for i, n in enumerate(sorted(set(titles)))}
    names = torch.tensor([lookup[t] for t in titles], device="cuda")
    packed, matcher, finder = np.load(CACHE / "cards.npy", mmap_mode="r"), Matcher(False).cuda(), Finder(False).cuda().eval()
    matcher.load_state_dict(torch.load(CACHE / "matcher.pt"))
    finder.load_state_dict(torch.load(CACHE / "finder.pt"))
    index = torch.cat([embed_all(matcher, torch.from_numpy(packed[i:i + 4096].copy()).cuda()) for i in range(0, len(packed), 4096)])
    matcher.eval()

    def look_up(vectors):
        s = vectors.float() @ index.T
        top, at = s.max(1)
        s[names[None] == names[at][:, None]] = -1
        return names[at], top, top - s.max(1).values, at

    print("REAL PICTURES")
    drawn = []
    for file, entry in json.loads((TEST / "labels.json").read_text(encoding="utf-8")).items():
        image = cv2.imread(str(TEST / file))
        found = find(finder, image)
        print(f"{file}: {len(entry['cards'])} labelled, {len(found)} found")
        for card in entry["cards"]:
            truth = np.float32(card["corners"])
            side = np.linalg.norm(truth[1] - truth[0])
            _, q = min(found, key=lambda f: np.linalg.norm(f[1].mean(0) - truth.mean(0)), default=(0, None))
            if q is None or np.linalg.norm(q.mean(0) - truth.mean(0)) > side / 2:
                print(f"  {card['name']:22} NOT FOUND")
                continue
            error = min(np.linalg.norm(np.roll(q, r, 0) - truth, axis=1).mean() for r in range(4)) / side
            line = f"  {card['name']:22} corners off by {error:5.1%}"
            for width in (None, 60, 40, 28):
                _, score, margin, at = look_up(matcher(flatten(image, q, width)))
                k = score.argmax()
                right = titles[at[k].item()] == card["name"]
                line += f" | {width or 'full'}: {'ok' if right else titles[at[k].item()][:18]} {score[k]:.2f} +{margin[k]:.2f}"
            print(line)
        for s, q in found:
            cv2.polylines(image, [np.int32(q)], True, (255, 255, 0), 6)
            cv2.line(image, *[tuple(int(v) for v in p) for p in q[:2]], (0, 255, 255), 12)
            _, score, margin, at = look_up(matcher(flatten(image, q)))
            k = score.argmax()
            label = f"{titles[at[k].item()]} {score[k]:.2f} +{margin[k]:.2f}"
            cv2.putText(image, label, tuple(int(v) for v in q.mean(0) - [180, 0]), 0, 1.3, (0, 0, 0), 10)
            cv2.putText(image, label, tuple(int(v) for v in q.mean(0) - [180, 0]), 0, 1.3, (255, 255, 255), 3)
        drawn.append(cv2.resize(image, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA))
    if len(sys.argv) > 1:
        cv2.imwrite(sys.argv[1], np.hstack(drawn))

    print("MADE-UP PHOTOS, one look each")
    torch.manual_seed(2), np.random.seed(2)
    good, scores, margins = [], [], []
    for width in (112, 60, 40, 28):
        right = []
        for _ in range(8):
            pick = torch.randint(len(packed), (256,))
            clean = load(torch.from_numpy(packed[np.sort(pick.numpy())].copy()).cuda(), slice(None))
            truth = names[torch.from_numpy(np.sort(pick.numpy())).cuda()]
            guess, score, margin, _ = look_up(matcher(photograph(clean, clean[torch.randperm(256, device="cuda")], width)))
            right.append(guess == truth), scores.append(score), margins.append(margin)
        good += right
        print(f"  {width:3} px wide: {torch.cat(right).float().mean():.1%} right")
    good, scores, margins = torch.cat(good), torch.cat(scores), torch.cat(margins)
    print("HOW SURE TO BE   score  margin -> answered, of those right")
    for s in (0.4, 0.5, 0.6, 0.7):
        for m in (0.03, 0.06, 0.1, 0.15):
            said = (scores > s) & (margins > m)
            print(f"  {s:.2f}  {m:.2f} -> {said.float().mean():.1%}  {good[said].float().mean():.2%}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
