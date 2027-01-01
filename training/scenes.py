"""Makes up photos of cards on a table, with the exact corners of every card."""
import math
import os
import random
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"   # many copies of this run side by side
import cv2
import numpy as np

cv2.setNumThreads(1)
CACHE = Path(__file__).resolve().parent.parent / "cache"
SIZE = 512
ASPECT = 88 / 63  # a card is 1 wide and this tall
CORNERS = np.float32([[-.5, -ASPECT / 2], [.5, -ASPECT / 2], [.5, ASPECT / 2], [-.5, ASPECT / 2]])


class Scenes:
    def __init__(self, low=False):
        self.low = low   # only low camera angles, for testing
        self.cards = np.load(CACHE / "scene_cards.npy", mmap_mode="r")
        self.textures = np.load(CACHE / "textures.npy", mmap_mode="r")
        self.rooms = np.load(CACHE / "rooms.npy", mmap_mode="r")
        h, w = self.cards.shape[1:3]
        self.mask = np.zeros((h, w), np.uint8)
        r = round(w * 0.048)
        cv2.rectangle(self.mask, (r, 0), (w - 1 - r, h - 1), 255, -1)
        cv2.rectangle(self.mask, (0, r), (w - 1, h - 1 - r), 255, -1)
        for x in (r, w - 1 - r):
            for y in (r, h - 1 - r):
                cv2.circle(self.mask, (x, y), r, 255, -1)

    # ---------- the table ----------

    def camera(self):
        """Homography from the table plane (in card widths) to the picture."""
        f = random.uniform(480, 900)
        width = math.exp(random.uniform(math.log(17), math.log(190)))
        # Across a room, a card on a table is seen from a very low angle.
        tilt = math.radians(random.uniform(56, 76) if self.low else random.triangular(0, 77, 52))
        roll = math.radians(random.gauss(0, 12))
        rx = np.array([[1, 0, 0], [0, math.cos(tilt), math.sin(tilt)], [0, -math.sin(tilt), math.cos(tilt)]])
        rz = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
        r = rz @ rx
        k = np.array([[f, 0, SIZE / 2], [0, f, SIZE / 2], [0, 0, 1]])
        return k @ np.column_stack([r[:, 0], r[:, 1], [0, 0, f / width]])

    def background(self, h):
        room = self.rooms[random.randrange(len(self.rooms))]
        s = random.randint(200, 420)
        x, y = random.randint(0, 1024 - s), random.randint(60, 480 - min(s, 420))
        scene = cv2.resize(room[y:y + s, x:x + s], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        if random.random() < 0.1:
            return scene.copy()

        def lay(image, size, corners=None):
            """Cover the whole plane, or one rectangle on it, with a repeating picture."""
            nonlocal scene
            to_plane = np.diag([size / image.shape[1], size / image.shape[1], 1])
            flags = cv2.INTER_LINEAR
            layer = cv2.warpPerspective(image, h @ to_plane, (SIZE, SIZE), flags=flags, borderMode=cv2.BORDER_WRAP)
            if corners is None:
                scene = layer
                return
            polygon = project(h, corners)
            if polygon is not None:
                m = np.zeros((SIZE, SIZE), np.uint8)
                cv2.fillPoly(m, [np.int32(np.clip(polygon, -4000, 4000))], 255)
                scene = np.where(m[..., None] > 0, layer, scene)

        table = self.textures[random.randrange(len(self.textures))]
        if random.random() < 0.2:
            table = np.full((64, 64, 3), np.random.randint(0, 256, 3), np.uint8)
        if random.random() < 0.35:   # the far edge of the table is in view
            y0 = project(np.linalg.inv(h), np.float32([[SIZE / 2, random.uniform(20, 220)]]))[0][1]
            lay(np.ascontiguousarray(table), random.uniform(5, 25), np.float32([[-60, y0], [60, y0], [60, y0 + 90], [-60, y0 + 90]]))
        else:
            lay(np.ascontiguousarray(table), random.uniform(5, 25))
        for _ in range(random.choice([0, 0, 1, 1, 2])):   # playmats
            art = self.art() if random.random() < 0.7 else np.ascontiguousarray(self.textures[random.randrange(len(self.textures))])
            w, d = random.uniform(8, 11), random.uniform(4.5, 6)
            c = np.float32([[0, 0], [w, 0], [w, d], [0, d]]) + np.float32([random.uniform(-9, 2), random.uniform(-7, 3)])
            lay(cv2.resize(art, (512, 300)), w, c)
        return scene.copy()

    def art(self):
        card = self.cards[random.randrange(len(self.cards))]
        return cv2.resize(card[20:86, 9:103], (512, 360), interpolation=cv2.INTER_CUBIC)

    # ---------- things on the table ----------

    def layout(self, h):
        """Centre and angle of each card."""
        inverse = np.linalg.inv(h)
        spots, crowded = [], random.random() < 0.3
        sides = [0, 0, 180, 180, 90, 270]
        loose = random.choice([0.1, 0.1, 0.9])   # neat rows, or cards dropped anywhere
        for _ in range(random.choice([0, 1, 2, 4, 6, 9, 13, 18, 26])):
            for _ in range(6):
                spot = project(inverse, np.float32([[random.uniform(-10, SIZE + 10), random.uniform(-10, SIZE + 10)]]))[0]
                if np.abs(spot).max() > 200:
                    continue
                if crowded or all(np.hypot(*(spot - s[0])) > 1.25 for s in spots):
                    break
            else:
                continue
            angle = random.choice(sides) + (90 if random.random() < 0.25 else 0) + random.gauss(0, 5)
            if random.random() < loose:
                angle = random.uniform(0, 360)
            spots.append((spot, angle))
            if random.random() < 0.12:   # a pile, each card showing the top of the one below
                step = turn(np.float32([[0, random.uniform(0.15, 0.4)]]), angle)[0]
                for i in range(1, random.randint(2, 5)):
                    spots.append((spot + step * i, angle + random.gauss(0, 1.5)))
        return spots

    def clutter(self, scene, count):
        for _ in range(count):
            x, y = random.randint(0, SIZE), random.randint(0, SIZE)
            s, color = int(random.triangular(4, 130, 12)), [random.randint(0, 255) for _ in range(3)]
            kind = random.random()
            if kind < 0.3:
                cv2.circle(scene, (x, y), s // 2 + 2, color, -1, cv2.LINE_AA)
            elif kind < 0.6:
                box = cv2.boxPoints(((x, y), (s, s * random.uniform(0.3, 1)), random.uniform(0, 180)))
                cv2.fillPoly(scene, [np.int32(box)], color, cv2.LINE_AA)
            elif kind < 0.75:
                for i in range(random.randint(1, 6)):
                    cv2.putText(scene, "".join(random.choices("abcdefg hiklmnorstu", k=random.randint(4, 24))), (x, y + i * (s // 6 + 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.2 + s / 200, color, 1, cv2.LINE_AA)
            elif kind < 0.9:
                n, g = random.randint(3, 10), random.randint(6, 22)   # keyboards, dice trays
                for i in range(n):
                    for j in range(random.randint(2, 5)):
                        cv2.rectangle(scene, (x + i * g, y + j * g), (x + i * g + g - 3, y + j * g + g - 3), color, -1)
            else:
                cv2.line(scene, (x, y), (random.randint(0, SIZE), random.randint(0, SIZE)), color, random.randint(1, 8), cv2.LINE_AA)

    def decoy_picture(self):
        """The face of something flat that is not a card."""
        kind, w, h = random.random(), random.randint(40, 150), random.randint(40, 150)
        color = lambda: [random.randint(0, 255) for _ in range(3)]
        if kind < 0.2:      # a photo or a screen showing one
            room, x, y = self.rooms[random.randrange(len(self.rooms))], random.randint(0, 800), random.randint(100, 250)
            s = random.randint(60, 220)
            image = cv2.resize(room[y:y + s, x:x + s], (w, h), interpolation=cv2.INTER_AREA)
        elif kind < 0.35:   # art without a card around it: posters, book covers, box lids
            image = cv2.resize(self.art(), (w, h), interpolation=cv2.INTER_AREA)
        elif kind < 0.5:    # wood, cloth, tile
            t, x, y = self.textures[random.randrange(len(self.textures))], random.randint(0, 350), random.randint(0, 350)
            image = cv2.resize(t[y:y + 160, x:x + 160], (w, h), interpolation=cv2.INTER_AREA)
        else:
            image = np.full((h, w, 3), color() if random.random() < 0.5 else [random.choice([15, 40, 225, 250])] * 3, np.uint8)
            ink = color() if random.random() < 0.4 else [random.choice([20, 235])] * 3
            if kind < 0.65:   # a printed page or a phone full of text
                for y in range(random.randint(8, 20), h - 6, random.randint(6, 14)):
                    cv2.line(image, (random.randint(4, 14), y), (random.randint(w // 2, w - 5), y), ink, random.randint(1, 3))
            elif kind < 0.78:   # windows, panels, keypads
                for x in np.linspace(0, w, random.randint(2, 5)):
                    cv2.line(image, (int(x), 0), (int(x), h), ink, random.randint(1, 5))
                for y in np.linspace(0, h, random.randint(2, 6)):
                    cv2.line(image, (0, int(y)), (w, int(y)), ink, random.randint(1, 5))
            elif kind < 0.9:    # packaging: a few blocks of colour
                for _ in range(random.randint(1, 5)):
                    x, y = random.randint(0, w), random.randint(0, h)
                    cv2.rectangle(image, (x, y), (x + random.randint(5, 70), y + random.randint(5, 50)), color(), -1)
        if random.random() < 0.5:   # a frame or bezel
            cv2.rectangle(image, (0, 0), (w - 1, h - 1), color() if random.random() < 0.5 else [random.choice([10, 30, 240])] * 3, random.randint(2, 14))
        return image

    def decoys(self, scene, owner, h, count):
        """Card-like shapes that are not cards, lying on the table or standing behind it."""
        for _ in range(count):
            image = self.decoy_picture()
            if random.random() < 0.6:
                spot = project(np.linalg.inv(h), np.float32([[random.uniform(0, SIZE), random.uniform(0, SIZE)]]))[0]
                if np.abs(spot).max() > 200:
                    continue
                w = math.exp(random.uniform(math.log(0.35), math.log(4)))
                half = np.float32([w, w * random.uniform(0.4, 2.2)]) / 2
                quad = project(h, turn(np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half, random.uniform(0, 360)) + spot)
            else:
                w = math.exp(random.uniform(math.log(10), math.log(200)))
                half = np.float32([w, w * random.uniform(0.4, 2.2)]) / 2
                quad = turn(np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half, random.gauss(0, 12))
                quad = np.float32(quad + [random.uniform(0, SIZE), random.uniform(0, SIZE)] + np.random.normal(0, w * 0.06, (4, 2)))
            if quad is not None and np.abs(quad).max() < 3000:
                self.paste(scene, owner, -1, image, np.full(image.shape[:2], 255, np.uint8), quad)

    def paste(self, scene, owner, index, texture, mask, quad):
        lo = np.maximum(np.floor(quad.min(0)).astype(int) - 2, 0)
        hi = np.minimum(np.ceil(quad.max(0)).astype(int) + 3, SIZE)
        if (hi - lo < 2).any():
            return
        width = max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3]))
        scale = min(1, max(0.1, width * 1.4 / texture.shape[1]))
        if scale < 1:
            texture = cv2.resize(texture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, texture.shape[1::-1], interpolation=cv2.INTER_AREA)
        h, w = mask.shape
        m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(quad - lo))
        size = tuple(int(v) for v in hi - lo)
        image = cv2.warpPerspective(texture, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.warpPerspective(mask, m, size, flags=cv2.INTER_LINEAR)
        view = scene[lo[1]:hi[1], lo[0]:hi[0]]
        a = alpha[..., None].astype(np.float32) / 255
        view[:] = (view * (1 - a) + image * a).astype(np.uint8)
        owner[lo[1]:hi[1], lo[0]:hi[0]][alpha > 127] = index

    def make(self):
        """Returns the picture, each card's corners (from its own top-left, clockwise) and its visible share."""
        h = self.camera()
        scene = self.background(h)
        self.clutter(scene, random.choice([0, 2, 5, 10]))
        owner = np.full((SIZE, SIZE), -1, np.int16)
        empty = random.random() < 0.2   # often there is no card at all
        if empty and random.random() < 0.6:
            room, k = self.rooms[random.randrange(len(self.rooms))], random.randint(160, 420)
            x, y = random.randint(0, 1024 - k), random.randint(40, 500 - k)
            scene = cv2.resize(room[y:y + k, x:x + k], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        self.decoys(scene, owner, h, random.choice([0, 1, 2, 4, 8]))
        sleeve = [random.randint(0, 255) for _ in range(3)] if random.random() < 0.6 else None
        if sleeve and random.random() < 0.5:   # most sleeves are black, or dark grey under a light
            sleeve = [max(0, random.choice([8, 30, 70, 100]) + random.randint(-8, 8))] * 3
        quads = []
        for spot, angle in [] if empty else self.layout(h):
            quad = project(h, turn(CORNERS, angle) + spot)
            if quad is None or np.abs(quad).max() > 3000:
                continue
            shadow = np.int32(quad + np.float32([random.uniform(0, 3), random.uniform(0, 4)]))
            if random.random() < 0.7:
                x, y, w, d = cv2.boundingRect(shadow)
                x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, SIZE), min(y + d, SIZE)
                if x1 > x0 and y1 > y0:
                    m = np.zeros((y1 - y0, x1 - x0, 1), np.uint8)
                    cv2.fillPoly(m, [shadow - [x0, y0]], 1)
                    scene[y0:y1, x0:x1] = np.where(m > 0, scene[y0:y1, x0:x1] * 0.6, scene[y0:y1, x0:x1]).astype(np.uint8)
            if sleeve and random.random() < 0.85:
                outer = project(h, turn(CORNERS * random.uniform(1.03, 1.07), angle) + spot)
                if outer is not None:
                    self.paste(scene, owner, -1, np.full((*self.mask.shape, 3), sleeve, np.uint8), self.mask, outer)
            card = np.ascontiguousarray(self.cards[random.randrange(len(self.cards))])
            self.paste(scene, owner, len(quads), card, self.mask, quad)
            quads.append(quad)
        before = scene.copy()
        self.clutter(scene, random.choice([0, 0, 1, 3]))   # dice and hands on top of cards
        owner[(before != scene).any(2)] = -1
        areas = [max(cv2.contourArea(np.float32(q)), 1) for q in quads]
        counts = np.bincount(owner[owner >= 0].astype(int), minlength=len(quads))
        if random.random() < 0.4:
            scene = cv2.imdecode(cv2.imencode(".jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, random.randint(40, 95)])[1], cv2.IMREAD_COLOR)
        return scene, np.float32(quads).reshape(-1, 4, 2), np.float32([c / a for c, a in zip(counts, areas)])


def project(h, points):
    p = np.column_stack([points, np.ones(len(points))]) @ h.T
    if (p[:, 2] * np.sign(p[0, 2]) <= 1e-6).any():
        return None
    return np.float32(p[:, :2] / p[:, 2:])


def turn(points, degrees):
    a = math.radians(degrees)
    return points @ np.float32([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])


if __name__ == "__main__":   # a contact sheet to look at
    import time
    scenes, sheet, start = Scenes(), [], time.time()
    random.seed(5)
    for _ in range(12):
        image, quads, seen = scenes.make()
        for q, s in zip(quads, seen):
            if s > 0.15:
                cv2.polylines(image, [np.int32(q)], True, (255, 255, 0) if s > 0.55 else (0, 0, 255), 1)
                cv2.line(image, *[tuple(int(v) for v in p) for p in q[:2]], (0, 255, 255), 2)
        sheet.append(image)
    print(f"{(time.time() - start) / 12 * 1000:.0f} ms per scene")
    cv2.imwrite(sys.argv[1], cv2.resize(np.vstack([np.hstack(sheet[i:i + 4]) for i in range(0, 12, 4)]), None, fx=0.75, fy=0.75))
