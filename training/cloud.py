"""Trains on a rented computer at Modal, so this PC stays free.

Usage: python training/cloud.py [finder steps] [matcher steps]
       writes cache/finder-new.pt and cache/matcher-new.pt here

The first run uploads about 4 GB of card pictures and backgrounds, which stay there for next
time. Your own pictures are uploaded for each round and deleted when it ends, even if it fails.
Each of the two machines stops by itself after 90 minutes at most, which caps the cost.
Before the first run: .venv/Scripts/modal setup
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
FILES = ["cards.npy", "cards.json", "scene_cards.npy", "textures.npy", "rooms.npy"]   # from cache/
SCENES = 16000
WORK = "/root/work"   # on the rented machine
PICTURES = "card-scanner-pictures"

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.1", "torchvision==0.29.1", index_url="https://download.pytorch.org/whl/cu126")
    .pip_install("numpy==2.6.0", "opencv-python-headless==5.1.0.95")
    .add_local_dir(str(HERE), WORK + "/training", ignore=["__pycache__"])
)
app = modal.App("card-scanner-training", image=image)
data = modal.Volume.from_name("card-scanner-data", create_if_missing=True)
pictures = modal.Volume.from_name(PICTURES, create_if_missing=True)
machine = dict(gpu="A10", memory=16384, timeout=90 * 60, volumes={"/data": data, "/pictures": pictures})


def prepare(names):
    """Copies everything to the machine's own disk, which is much faster to read from."""
    cache = Path(WORK, "cache")
    cache.mkdir(exist_ok=True)
    for name in names:
        shutil.copy(f"/data/{name}", cache / name)
    shutil.copytree("/pictures", Path(WORK, "training-data"), dirs_exist_ok=True)
    return cache


def run(*command):
    print("$", *command, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, command)], cwd=WORK, check=True)


@app.function(cpu=8, **machine)
def finder(weights, steps):
    cache = prepare(["scene_cards.npy", "textures.npy", "rooms.npy"])
    (cache / "finder.pt").write_bytes(weights)
    run("training/render.py", SCENES, 14)   # quick to make, so they are not kept
    run("training/train_finder.py", steps, "cache/finder.pt")
    return (cache / "finder-new.pt").read_bytes()


@app.function(cpu=2, **machine)
def matcher(weights, steps):
    cache = prepare(["cards.npy", "cards.json"])
    (cache / "matcher.pt").write_bytes(weights)
    run("training/train_matcher.py", steps, "cache/matcher.pt")
    return (cache / "matcher-new.pt").read_bytes()


def upload():
    there = {f.path.lstrip("/"): f.size for f in data.listdir("/")}
    missing = [f for f in FILES if there.get(f) != (CACHE / f).stat().st_size]
    if missing:
        print("Uploading once:", ", ".join(missing), flush=True)
        with data.batch_upload(force=True) as batch:
            for f in missing:
                batch.put_file(str(CACHE / f), f"/{f}")
    with pictures.batch_upload(force=True) as batch:
        for folder in ("pictures", "about"):
            batch.put_directory(str(CACHE.parent / "training-data" / folder), f"/{folder}")


if __name__ == "__main__":
    CACHE, start = HERE.parent / "cache", time.time()
    steps = [int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((1, 6000), (2, 3000))]
    try:
        with modal.enable_output(), app.run():
            upload()
            print(f"Uploaded after {time.time() - start:.0f}s. Training...", flush=True)
            jobs = {kind: job.spawn((CACHE / f"{kind}.pt").read_bytes(), n) for kind, job, n in (("finder", finder, steps[0]), ("matcher", matcher, steps[1]))}
            for kind, job in jobs.items():
                (CACHE / f"{kind}-new.pt").write_bytes(job.get())
                print(f"{kind} finished after {(time.time() - start) / 60:.0f} minutes", flush=True)
    finally:
        modal.Volume.objects.delete(PICTURES, allow_missing=True)
        print("Your pictures are deleted from Modal.")
