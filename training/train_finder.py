"""Trains the network that finds cards in the camera picture.

Usage: python training/train_finder.py [steps] [weights to start from]     writes cache/finder-new.pt
Needs the scenes made by render.py. Also uses the checked pictures in training-data, if any.

For every cell of a grid (one per 4 pixels) it predicts: is this a card's centre,
where are its four corners, and which corner is the card's own top-left.
"""
import pickle
import queue
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes import CACHE, SIZE  # noqa: E402  (first, so its thread limit applies)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from real import Crops  # noqa: E402

STRIDE, MOST, UNIT = 4, 64, 16.0
REAL = 0.25   # share of each batch that comes from real pictures
GRID = SIZE // STRIDE
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def separable(a, b):
    return nn.Sequential(nn.Conv2d(a, a, 5, padding=2, groups=a, bias=False), nn.BatchNorm2d(a), nn.ReLU(inplace=True),
                         nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Finder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small   # BSD-3 licence
        self.body = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None).features[:12]
        self.taps, widths, c = [1, 3, 8, 11], [16, 24, 48, 96], 64
        self.side = nn.ModuleList(nn.Conv2d(w, c, 1) for w in widths)
        self.mix = nn.ModuleList(separable(c, c) for _ in range(3))
        self.head = nn.Sequential(separable(c, c), nn.Conv2d(c, 13, 1))
        nn.init.constant_(self.head[1].bias[:1], -4.0)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        """x: RGB, 0 to 1. Returns [centre score, 8 corner offsets in pixels, 4 orientation scores]."""
        x, seen = (x - self.mean) / self.std, []
        for i, layer in enumerate(self.body):
            x = layer(x)
            if i in self.taps:
                seen.append(x)
        x = self.side[3](seen[3])
        for i in (2, 1, 0):
            x = self.mix[i](F.interpolate(x, scale_factor=2.0, mode="nearest") + self.side[i](seen[i]))
        y = self.head(x)
        return torch.cat([y[:, :1], y[:, 1:9] * UNIT, y[:, 9:]], 1)


def targets(quads, seen):
    """What the network should answer at each grid cell."""
    gy, gx = np.mgrid[0:GRID, 0:GRID] + 0.5
    heat, care = np.zeros((GRID, GRID), np.float32), np.ones((GRID, GRID), np.float32)
    who, kept, n = np.full((GRID, GRID), -1, np.int16), np.zeros((MOST, 4, 2), np.float32), 0
    for q, s in zip(quads, seen):
        c = crossing(q)
        side = min(np.linalg.norm(q[1] + q[2] - q[0] - q[3]), np.linalg.norm(q[2] + q[3] - q[0] - q[1])) / 2 / STRIDE
        d2 = (gx - c[0] / STRIDE) ** 2 + (gy - c[1] / STRIDE) ** 2
        inside = 0 <= c[0] < SIZE and 0 <= c[1] < SIZE
        if s >= 0.5 and inside and side * STRIDE > 7 and n < MOST:
            peak = np.exp(-d2 / (2 * max(0.8, side * 0.1) ** 2))
            y, x = int(c[1] / STRIDE), int(c[0] / STRIDE)
            peak[y, x] = 1
            heat = np.maximum(heat, peak)
            near = d2 < max(1.0, side * 0.18) ** 2
            near[y, x] = True
            who[near], kept[n], n = n, q, n + 1
        elif s > 0.1:
            care[d2 < max(1.5, side * 0.4) ** 2] = 0
    care[heat > 0.99] = 1
    return heat.astype(np.float32), care, who, kept


class Pool:
    """Scenes held on the graphics card. Each is used several times, with different
    light, blur and rotation. A background thread keeps swapping in new ones."""

    def __init__(self, room=3500, crops=None):
        self.files, self.crops = sorted((CACHE / "scenes").glob("*.pkl")), crops
        self.queue, self.parts, self.count, self.room = queue.Queue(60), None, 0, room
        threading.Thread(target=self.read, daemon=True).start()
        while self.count < room - 8:
            self.add()

    def read(self):
        if self.crops:
            while True:
                rows = [self.crops.make(targets, STRIDE) for _ in range(8)]
                self.queue.put([torch.from_numpy(np.stack(c)) for c in zip(*rows)])
        while True:
            random.shuffle(self.files)
            for i in range(0, len(self.files), 8):   # mix scenes from several files
                group = [s for f in self.files[i:i + 8] for s in pickle.loads(f.read_bytes())]
                random.shuffle(group)
                for j in range(0, len(group) - 7, 8):
                    rows = []
                    for jpeg, quads, seen in group[j:j + 8]:
                        image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[..., ::-1].transpose(2, 0, 1).copy()
                        rows.append((image, *targets(quads, seen)))
                    self.queue.put([torch.from_numpy(np.stack(c)) for c in zip(*rows)])

    def add(self):
        batch = self.queue.get()
        if self.parts is None:
            self.parts = [torch.empty((self.room, *t.shape[1:]), dtype=t.dtype, device="cuda") for t in batch]
        at = torch.arange(self.count, self.count + len(batch[0]), device="cuda") % self.room
        for part, t in zip(self.parts, batch):
            part[at] = t.cuda()
        self.count += len(batch[0])

    def take(self, n):
        at = torch.randint(min(self.count, self.room), (n,), device="cuda")
        image, heat, care, who, quads = (p[at] for p in self.parts)
        if random.random() < 0.3:
            k = random.randint(1, 3)
            image, heat, care, who = (torch.rot90(t, k, (-2, -1)) for t in (image, heat, care, who))
            for _ in range(k):
                quads = torch.stack([quads[..., 1], SIZE - quads[..., 0]], -1)
        return image, heat, care, who.long(), quads


def crossing(q):
    a, b = q[2] - q[0], q[3] - q[1]
    d = a[0] * b[1] - a[1] * b[0]
    if abs(d) < 1e-6:
        return q.mean(0)
    return q[0] + a * (((q[1] - q[0])[0] * b[1] - (q[1] - q[0])[1] * b[0]) / d)


def blur(x, sigma, angle=None):
    """Soft focus, or a smear in one direction if an angle is given."""
    r = int(3 * sigma + 1)
    d = torch.arange(-r, r + 1, device=x.device).float()
    yy, xx = d[:, None], d[None]
    if angle is None:
        k = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    else:
        along, across = xx * np.cos(angle) + yy * np.sin(angle), yy * np.cos(angle) - xx * np.sin(angle)
        k = torch.exp(-(along**2) / (2 * sigma**2) - across**2 / 0.3)
    return F.conv2d(F.pad(x, (r, r, r, r), mode="replicate"), (k / k.sum()).expand(3, 1, -1, -1), groups=3)


def develop(x):
    """Room light, glare, blur and noise. x: RGB, 0 to 1."""
    n, d = len(x), x.device
    rand = lambda low, high: torch.rand(n, 1, 1, 1, device=d) * (high - low) + low
    yy, xx = torch.meshgrid(*[torch.linspace(-.5, .5, SIZE, device=d)] * 2, indexing="ij")
    angle, warm = rand(0, 6.2832), torch.randn(n, 1, 1, 1, device=d) * 0.22 + 0.12
    x = x * (1 + rand(0, 0.6) * (xx * angle.cos() + yy * angle.sin()))
    x = x * torch.cat([1 + warm, torch.ones_like(warm), 1 - warm], 1).clamp(0.1) * torch.exp(torch.randn(n, 3, 1, 1, device=d) * 0.06)
    x = x.clamp(1e-4) ** rand(0.65, 1.5) * rand(0.45, 1.25)
    for p in (0.6, 0.4, 0.2):
        shine = torch.exp(-((xx - rand(-.5, .5)) ** 2 + (yy - rand(-.5, .5)) ** 2) / (2 * rand(0.02, 0.25) ** 2))
        x = x + shine * rand(0.1, 1.6) * (rand(0, 1) < p)
    haze = rand(0, 0.15)
    x = (x * (1 - haze) + haze).clamp(0, 1)
    parts = []
    for part in x.chunk(8):
        if random.random() < 0.6:
            part = blur(part, random.uniform(0.3, 1.5))
        elif random.random() < 0.4:
            part = blur(part, random.uniform(0.8, 2.2), random.uniform(0, 3.14))
        parts.append(part)
    x = torch.cat(parts)
    return (x + torch.randn_like(x) * rand(0, 0.035)).clamp(0, 1)


def touch_up(x):
    """Real pictures already have real light and blur, so these only vary a little."""
    rand = lambda low, high: torch.rand(len(x), 1, 1, 1, device=x.device) * (high - low) + low
    warm = torch.randn(len(x), 1, 1, 1, device=x.device) * 0.06
    x = x.clamp(1e-4) ** rand(0.75, 1.35) * rand(0.7, 1.2) * torch.cat([1 + warm, torch.ones_like(warm), 1 - warm], 1)
    if random.random() < 0.4:
        x = blur(x, random.uniform(0.3, 0.9))
    return (x + torch.randn_like(x) * rand(0, 0.02)).clamp(0, 1)


def losses(out, heat, care, who, quads):
    p = out[:, 0].float().sigmoid().clamp(1e-4, 1 - 1e-4)
    at = heat > 0.99
    focal = torch.where(at, (1 - p) ** 2 * p.log(), (1 - heat) ** 4 * p**2 * (1 - p).log())
    center = -(focal * care).sum() / at.sum().clamp(min=1)
    b, y, x = torch.where(who >= 0)
    if not len(b):
        return center, out.sum() * 0, out.sum() * 0, 0.0
    target = quads[b, who[b, y, x]]
    here = torch.stack([x + 0.5, y + 0.5], 1).float() * STRIDE
    guess = out[b, 1:9, y, x].float().view(-1, 4, 2) + here[:, None]
    size = (target - target.roll(1, 1)).norm(dim=2).mean(1)
    # The corner order is free (any rotation of the four); orientation is a separate question.
    wrong = torch.stack([(guess - target.roll(-k, 1)).abs().sum(2).mean(1) / size for k in range(4)], 1)
    best, k = wrong.min(1)
    turn = F.cross_entropy(out[b, 9:13, y, x].float(), k)
    return center, best.mean(), turn, (out[b, 9:13, y, x].argmax(1) == k).float().mean().item()


def main():
    steps, batch = int(sys.argv[1]) if len(sys.argv) > 1 else 6000, 32
    model, rate = Finder().cuda(), 2e-3
    if len(sys.argv) > 2:
        model.load_state_dict(torch.load(sys.argv[2]))
        rate = 1e-3
    pool, crops = Pool(), Crops(SIZE)
    real = Pool(600, crops) if crops.items else None
    print(f"{len(pool.files)} files of scenes, {len(crops.items)} real pictures", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps, pct_start=0.1)
    scaler, totals, start = torch.amp.GradScaler(), np.zeros(4), time.time()
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998), use_buffers=True)
    for step in range(1, steps + 1):
        if step % 4 == 0:
            pool.add()
            if real:
                real.add()
        extra = round(batch * REAL) if real else 0
        image, heat, care, who, quads = pool.take(batch - extra)
        image = develop(image.float() / 255)
        if real:
            more = real.take(extra)
            image = torch.cat([image, touch_up(more[0].float() / 255)])
            heat, care, who, quads = (torch.cat(pair) for pair in zip((heat, care, who, quads), more[1:]))
        with torch.autocast("cuda"):
            out = model(image)
        center, corner, turn, right = losses(out, heat, care, who, quads)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(center + 5 * corner + 0.5 * turn).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        scaler.step(optimizer), scaler.update(), schedule.step()
        average.update_parameters(model)
        totals += [center.item(), corner.item(), turn.item(), right]
        if step % 100 == 0:
            c, k, t, r = totals / 100
            print(f"{step}/{steps}  centre {c:.3f}  corner error {k:.3f}  orientation {r:.1%}  {time.time() - start:.0f}s", flush=True)
            totals[:] = 0
        if step % 500 == 0 or step == steps:
            torch.save(average.module.state_dict(), CACHE / "finder-new.pt")


if __name__ == "__main__":
    main()
