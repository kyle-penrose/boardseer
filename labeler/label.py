"""Label the test images: click each card's four corners and type its name.

Usage: python labeler/label.py [image folder]     (default: test-images)

Results go to labels.json inside the image folder:
{
  "IMG_0001.PNG": {
    "width": 2160, "height": 3840,
    "cards": [{"name": "Mind Stone", "corners": [[x, y], [x, y], [x, y], [x, y]]}]
  }
}
Corners are in image pixels, clockwise from the card's own top-left corner, so
they also record which way up the card is. Width, height and corners apply to
the image after its EXIF rotation, which is how browsers and OpenCV load it.
"""
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
FOLDER = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / "test-images").resolve()
LABELS = FOLDER / "labels.json"
PORT = 8770
TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
lock = threading.Lock()


def read_labels():
    return json.loads(LABELS.read_text(encoding="utf-8")) if LABELS.exists() else {}


def write_labels(labels):
    # Write to a second file first, so a crash can't leave half a labels.json.
    temp = LABELS.with_suffix(".tmp")
    temp.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, LABELS)


def list_files():
    files = sorted(f.name for f in FOLDER.iterdir() if f.is_file() and f.name not in ("labels.json", "labels.tmp"))
    images = [f for f in files if Path(f).suffix.lower() in TYPES]
    return images, [f for f in files if f not in images]


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = unquote(self.path)
        if path == "/":
            self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/data":
            images, skipped = list_files()
            with lock:
                labels = read_labels()
            self.reply(200, {"folder": str(FOLDER), "images": images, "skipped": skipped, "labels": labels})
        elif path.startswith("/image/") and path[7:] in list_files()[0]:
            name = path[7:]
            self.reply(200, (FOLDER / name).read_bytes(), TYPES[Path(name).suffix.lower()])
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        # Other websites can't send this content type here without permission.
        if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
            return self.reply(404, {"error": "not found"})
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if data["image"] not in list_files()[0]:
            return self.reply(400, {"error": "unknown image"})
        with lock:
            labels = read_labels()
            # Training pictures have more notes, such as what is not a card. Keep those.
            entry = {**labels.get(data["image"], {}), **{k: data[k] for k in ("width", "height", "cards")}}
            if data["cards"] or entry.get("not") or entry.get("unsure"):
                labels[data["image"]] = entry
            else:
                labels.pop(data["image"], None)
            write_labels(labels)
        self.reply(200, {"ok": True})

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, True would let two copies share the port


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    read_labels()  # stop now if labels.json is damaged
    server = Server(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}/"
    print(f"Labeling images in {FOLDER}\nOpen {url}   (Ctrl+C to stop)", flush=True)
    if "NO_BROWSER" not in os.environ:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
