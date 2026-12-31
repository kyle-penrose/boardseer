"""Downloads tabletop textures and indoor scenes to put behind the made-up training cards.

Powered by Poly Haven (https://polyhaven.com). All assets are CC0.
"""
import concurrent.futures as futures
import json
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "cache" / "backgrounds"
HEADERS = {"User-Agent": "mtg-table-scanner/0.1"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
        return r.read()


def choose(kind, wanted, unwanted, limit):
    assets = json.loads(get(f"https://api.polyhaven.com/assets?t={kind}"))
    return [k for k, a in assets.items() if wanted & set(a["categories"]) and not unwanted & set(a["categories"])][:limit]


def save(kind, name):
    files = json.loads(get(f"https://api.polyhaven.com/files/{name}"))
    entry = files["Diffuse"]["1k"]["jpg"] if kind == "textures" else files["hdri"]["1k"]["hdr"]
    path = OUT / kind / (name + Path(entry["url"]).suffix)
    if not path.exists():
        body = get(entry["url"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)


def attempt(job):
    try:
        save(*job)
    except (OSError, KeyError) as e:
        return f"{job}: {e!r}"


if __name__ == "__main__":
    jobs = [("textures", n) for n in choose("textures", {"wood", "fabric", "leather", "metal", "tiles", "plaster", "clean"},
                                            {"bark", "roofing", "terrain"}, 260)]
    jobs += [("hdris", n) for n in choose("hdris", {"indoor"}, {"collection: moon"}, 200)]
    with futures.ThreadPoolExecutor(6) as pool:
        errors = [e for e in pool.map(attempt, jobs) if e]
    print(len(jobs), "assets,", len(errors), "failed", *errors[:10], sep="\n")
