"""Trains the network that turns a flattened card into a vector to look up.

Usage: python training/train_matcher.py [steps] [weights to start from]     writes cache/matcher-new.pt

Each step shows it clean cards and badly photographed versions of the same cards,
and asks it to pair them up. Look-alike cards are put in the same batch on purpose.
Real photos of known cards from training-data are mixed in, if there are any.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import real

CACHE = Path(__file__).resolve().parent.parent / "cache"
W, H, DIM = 112, 160, 128


class Matcher(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small   # BSD-3 licence
        self.body = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None).features
        self.squeeze = nn.Sequential(nn.Conv2d(576, 96, 1), nn.BatchNorm2d(96), nn.Hardswish())
        self.out = nn.Linear(96 * 5 * 4, DIM)   # keeps where things are on the card, not just what they are

    def forward(self, x):
        """x: upright RGB cards, 0 to 1, 112 wide and 160 tall. Returns unit vectors."""
        mean = x.mean((2, 3), keepdim=True)
        spread = ((x - mean) ** 2).mean((2, 3), keepdim=True).sqrt()
        x = (x - mean) / (spread + 0.03)   # cancels the colour and strength of the light
        return F.normalize(self.out(self.squeeze(self.body(x)).flatten(1)), dim=1)


def load(cards, index):
    return cards[index].permute(0, 3, 1, 2).flip(1).float() / 255   # stored as BGR


def rand(n, low, high):
    return torch.rand(n, 1, 1, 1, device="cuda") * (high - low) + low


def chance(n, p):
    return (torch.rand(n, 1, 1, 1, device="cuda") < p).float()


def homography(corners):
    """Matrices that take output positions (-1 to 1) to the given corner positions."""
    n = len(corners)
    square = torch.tensor([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]], device="cuda").expand(n, 4, 2)
    x, y, u, v = square[..., 0], square[..., 1], corners[..., 0], corners[..., 1]
    o, z = torch.ones_like(x), torch.zeros_like(x)
    a = torch.cat([torch.stack([x, y, o, z, z, z, -u * x, -u * y], 2), torch.stack([z, z, z, x, y, o, -v * x, -v * y], 2)], 1)
    s = torch.linalg.solve(a, torch.cat([u, v], 1))
    return torch.cat([s, torch.ones(n, 1, device="cuda")], 1).view(n, 3, 3)


def glare(n, amount=None):
    """Light reflecting off a card or its sleeve: spots and streaks, up to pure white."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device="cuda"), torch.linspace(-1, 1, W, device="cuda"), indexing="ij")
    total = torch.zeros(n, 1, H, W, device="cuda")
    for p in (1, 0.4):
        a, dx, dy = rand(n, 0, 6.2832), xx - rand(n, -1.1, 1.1), yy - rand(n, -1.1, 1.1)
        along, across = dx * a.cos() + dy * a.sin(), dy * a.cos() - dx * a.sin()
        long, thin = rand(n, 0.25, 1.6), rand(n, 0.12, 0.5)
        spot = torch.exp(-((along / long) ** 2 + (across / thin) ** 2) ** rand(n, 0.8, 2.5))
        total = total + spot * (rand(n, 0.2, 1.8) if amount is None else amount) * chance(n, p)
    return total


def photograph(clean, other, width=None):
    """What the card finder would cut out of a real picture of these cards."""
    n = len(clean)
    # The frame of the card varies between printings, so sometimes keep only the art.
    swap = chance(n, 0.08)
    art = torch.zeros(1, 1, H, W, device="cuda")
    art[..., 18:88, 9:W - 9] = 1
    x = clean * (1 - swap) + swap * (clean * art + other.roll(1, 0) * (1 - art))
    # Dice, fingers and other cards on top.
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device="cuda"), torch.linspace(-1, 1, W, device="cuda"), indexing="ij")
    for p in (0.3, 0.12):
        cx, cy, rx, ry = rand(n, -1, 1), rand(n, -1, 1), rand(n, 0.08, 0.6), rand(n, 0.06, 0.45)
        dx, dy = (xx - cx) / rx, (yy - cy) / ry
        blob = torch.where(chance(n, 0.5) > 0, (dx**2 + dy**2 < 1).float(), ((dx.abs() < 1) & (dy.abs() < 1)).float()) * chance(n, p)
        x = x * (1 - blob) + blob * torch.where(chance(n, 0.5) > 0, torch.rand(n, 3, 1, 1, device="cuda").expand_as(x), other.roll(2, 0))
    # Corners that are not quite right, over whatever is next to the card.
    spread = torch.where(torch.rand(n, 1, 1, device="cuda") < 0.25, 0.13, 0.055)
    corners = torch.tensor([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]], device="cuda") + torch.randn(n, 4, 2, device="cuda").clamp(-2, 2) * spread
    p = torch.stack([xx, yy, torch.ones_like(xx)], 2).view(1, -1, 3) @ homography(corners).transpose(1, 2)
    grid = (p[..., :2] / p[..., 2:]).view(n, H, W, 2)
    beside = torch.where(chance(n, 0.6) > 0, torch.rand(n, 3, 1, 1, device="cuda").expand_as(x), other.roll(3, 0))
    outside = (grid.abs() > 1).any(3)[:, None].float()
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="border") * (1 - outside) + beside * outside
    # Cut off by the edge of the picture.
    angle, cut = rand(n, 0, 6.2832), chance(n, 0.12)
    x = x * (1 - cut * (xx * angle.cos() + yy * angle.sin() > rand(n, 0.35, 1)).float())
    # Distance: fewer pixels.
    parts = []
    for part in x.chunk(8):
        w = int(width or np.exp(np.random.uniform(np.log(24), np.log(130))))
        if w < W:
            part = F.interpolate(part, (int(w * H / W), w), mode="bilinear", antialias=True)
            if np.random.rand() < 0.6:
                part = blur(part, np.random.uniform(0.3, 0.9))
            part = part + torch.randn_like(part) * np.random.uniform(0, 0.04)
            part = F.interpolate(part, (H, W), mode="bilinear", align_corners=False)
        elif np.random.rand() < 0.6:
            part = blur(part, np.random.uniform(0.3, 1.8))
        parts.append(part)
    x = torch.cat(parts)
    # Light.
    x = x.clamp(0, 1) ** rand(n, 0.6, 1.6)
    warm = torch.randn(n, 1, 1, 1, device="cuda") * 0.25 + 0.12
    x = x * torch.cat([1 + warm, torch.ones_like(warm), 1 - warm], 1).clamp(0.1) * rand(n, 0.4, 1.3)
    a = rand(n, 0, 6.2832)
    x = x * (1 + rand(n, 0, 0.4) * (xx * a.cos() + yy * a.sin()))
    x = x + glare(n) * chance(n, 0.6) * (1 + 0.15 * torch.randn(n, 3, 1, 1, device="cuda"))
    haze = rand(n, 0, 0.25)
    x = x * (1 - haze) + haze
    return (x + torch.randn_like(x) * rand(n, 0, 0.04)).clamp(0, 1)


def rephotograph(photos):
    """Real photos with some room around the card: cut them out a little differently each time."""
    n, room = len(photos), photos.shape[2] / H   # the card itself fills 1/room of the photo
    corners = torch.tensor([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]], device="cuda") + torch.randn(n, 4, 2, device="cuda").clamp(-2, 2) * 0.045
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device="cuda"), torch.linspace(-1, 1, W, device="cuda"), indexing="ij")
    p = torch.stack([xx, yy, torch.ones_like(xx)], 2).view(1, -1, 3) @ homography(corners).transpose(1, 2)
    x = F.grid_sample(photos, (p[..., :2] / p[..., 2:]).view(n, H, W, 2) / room, align_corners=False, padding_mode="border")
    warm = torch.randn(n, 1, 1, 1, device="cuda") * 0.08
    x = x.clamp(1e-4, 1) ** rand(n, 0.75, 1.35) * rand(n, 0.7, 1.2) * torch.cat([1 + warm, torch.ones_like(warm), 1 - warm], 1)
    x = x + glare(n) * chance(n, 0.15)
    return (x + torch.randn_like(x) * rand(n, 0, 0.02)).clamp(0, 1)


def blur(x, sigma):
    r = int(3 * sigma + 1)
    k = torch.exp(-torch.arange(-r, r + 1, device="cuda").float() ** 2 / (2 * sigma**2))
    k = (k / k.sum()).view(1, 1, 1, -1).expand(3, 1, 1, -1)
    return F.conv2d(F.conv2d(F.pad(x, (r, r, r, r), mode="replicate"), k, groups=3), k.transpose(2, 3), groups=3)


@torch.no_grad()
def embed_all(model, cards):
    model.eval()
    with torch.autocast("cuda"):
        out = torch.cat([model(load(cards, slice(i, i + 1024))) for i in range(0, len(cards), 1024)])
    model.train()
    return out.float()


@torch.no_grad()
def neighbours(vectors, names, k=12):
    """The most similar cards with a different name."""
    out = []
    for i in range(0, len(vectors), 2048):
        s = vectors[i:i + 2048] @ vectors.T
        s[names[i:i + 2048, None] == names[None]] = -1
        out.append(s.topk(k, 1).indices)
    return torch.cat(out)


@torch.no_grad()
def test(model, cards, names, count=2000):
    """How often a made-up photo of a card finds the right name among every card."""
    vectors, result = embed_all(model, cards), []
    model.eval()
    state = torch.random.get_rng_state(), torch.cuda.get_rng_state(), np.random.get_state()
    torch.manual_seed(1), np.random.seed(1)
    pick = torch.randint(len(cards), (count,), device="cuda")
    for width in (112, 60, 40, 28):
        good = 0
        for part in pick.chunk(count // 250):
            other = load(cards, torch.randint(len(cards), (len(part),), device="cuda"))
            with torch.autocast("cuda"):
                q = model(photograph(load(cards, part), other, width))
            good += (names[(q.float() @ vectors.T).argmax(1)] == names[part]).sum().item()
        result.append(f"{width}px {good / count:.1%}")
    torch.random.set_rng_state(state[0]), torch.cuda.set_rng_state(state[1]), np.random.set_state(state[2])
    model.train()
    return "  ".join(result)


def main():
    steps, batch = int(sys.argv[1]) if len(sys.argv) > 1 else 4000, 256
    faces = json.loads((CACHE / "cards.json").read_text(encoding="utf-8"))
    lookup = {n: i for i, n in enumerate(sorted({f["name"] for f in faces}))}
    names = torch.tensor([lookup[f["name"]] for f in faces], device="cuda")
    packed = np.load(CACHE / "cards.npy", mmap_mode="r")
    cards = torch.empty(packed.shape, dtype=torch.uint8, device="cuda")
    for i in range(0, len(cards), 2048):   # in pieces, to go easy on memory
        cards[i:i + 2048] = torch.from_numpy(packed[i:i + 2048].copy())
    model, scale, rate = Matcher().cuda(), nn.Parameter(torch.tensor(2.7, device="cuda")), 1.5e-3
    if len(sys.argv) > 2:
        model.load_state_dict(torch.load(sys.argv[2]))
        scale.data.fill_(3.5)
        rate = 5e-4
    optimizer = torch.optim.AdamW([{"params": model.parameters()}, {"params": [scale], "weight_decay": 0}], rate, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps, pct_start=0.1)
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998), use_buffers=True)
    scaler, total, start = torch.amp.GradScaler(), 0.0, time.time()
    photos, known = real.cards(W, H)
    if known:
        photos, known = torch.from_numpy(photos).cuda(), torch.tensor(known, device="cuda")
    print(f"{len(known)} real photos of cards", flush=True)
    near = neighbours(embed_all(model, cards), names) if len(sys.argv) > 2 else None
    for step in range(1, steps + 1):
        if step % 500 == 1 and step > 1:
            near = neighbours(embed_all(model, cards), names)
        pick = torch.randint(len(cards), (batch,), device="cuda")
        if near is not None:   # a quarter are random; the rest are their look-alikes
            seeds = pick[:batch // 4]
            alike = near[seeds[:, None], torch.randint(near.shape[1], (len(seeds), 3), device="cuda")]
            pick = torch.cat([seeds, alike.flatten()])
            pick = pick[torch.randperm(batch, device="cuda")]
        some = torch.randint(len(known), (min(len(known), batch // 10),), device="cuda") if len(known) else []
        if len(some):
            pick[:len(some)] = known[some]
        clean = load(cards, pick)
        photo = photograph(clean, clean[torch.randperm(batch, device="cuda")])
        if len(some):
            photo[:len(some)] = rephotograph(load(photos, some))
        with torch.autocast("cuda"):
            v = model(torch.cat([photo, clean, clean[:batch // 4].flip(2, 3)])).float()
        q, r, upside_down = v[:batch], v[batch:2 * batch], v[2 * batch:]
        s = scale.exp().clamp(max=60)
        same = (names[pick][:, None] == names[pick][None]) & ~torch.eye(batch, dtype=torch.bool, device="cuda")
        logits = (s * q @ r.T).masked_fill(same, -1e4)
        goal = torch.arange(batch, device="cuda")
        loss = F.cross_entropy(torch.cat([logits, s * q @ upside_down.T], 1), goal) + F.cross_entropy(logits.T, goal)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        scaler.step(optimizer), scaler.update(), schedule.step()
        average.update_parameters(model)
        total += loss.item()
        if step % 200 == 0:
            print(f"{step}/{steps}  loss {total / 200:.3f}  {time.time() - start:.0f}s", flush=True)
            total = 0.0
        if step % 1000 == 0 or step == steps:
            torch.save(average.module.state_dict(), CACHE / "matcher-new.pt")
            print("   right name first:", test(average.module, cards, names), flush=True)


if __name__ == "__main__":
    main()
