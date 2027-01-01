"""Keeps training pictures from the phone until the PC has fetched them.

There are two keys. The phone's key can only add pictures. Only the PC's key can
list, download or delete them, so a leaked phone link doesn't show anyone a picture.

  POST   /pictures/<id>   phone   body: one line of JSON, then the JPEG
  GET    /pictures        PC      [{"id", "size", "sha256"}]
  GET    /pictures/<id>   PC
  DELETE /pictures/<id>   PC
"""
import hashlib
import hmac
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FOLDER = Path(os.environ.get("FOLDER", "/data"))
PHONE_KEY, PC_KEY = os.environ["PHONE_KEY"], os.environ["PC_KEY"]
ORIGIN = os.environ.get("ORIGIN", "https://kyle-penrose.github.io")
MOST_EACH = int(os.environ.get("MOST_EACH", 8_000_000))
MOST_TOTAL = int(os.environ.get("MOST_TOTAL", 2_700_000_000))
ID = re.compile(r"/pictures/([0-9a-z-]{8,64})")
lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60   # seconds without any data before giving up on a connection
    was_read = False

    def reply(self, status, body=b"", kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        # Answering halfway through an upload looks like a lost connection to the phone,
        # so read the rest first, within reason.
        size = self.headers.get("Content-Length", "")
        left = min(int(size), 3 * MOST_EACH) if size.isdecimal() and not self.was_read else 0
        while left > 0 and (part := self.rfile.read(min(left, 65536))):
            left -= len(part)
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if self.headers.get("Origin") == ORIGIN:
            self.send_header("Access-Control-Allow-Origin", ORIGIN)
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def allowed(self, key):
        if hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {key}".encode()):
            return True
        self.reply(401, {"error": "wrong key"})
        return False

    def picture(self):
        found = ID.fullmatch(self.path)
        path = FOLDER / f"{found[1]}.bin" if found else None
        if path and (self.command == "POST" or path.exists()):
            return path
        self.reply(404, {"error": "not found"})

    def do_OPTIONS(self):
        if self.headers.get("Origin") != ORIGIN:
            return self.reply(403, {"error": "not from here"})
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", ORIGIN)
        self.send_header("Access-Control-Allow-Methods", "POST")
        self.send_header("Access-Control-Allow-Headers", "authorization, content-type")
        self.send_header("Access-Control-Max-Age", "7200")
        self.end_headers()

    def do_POST(self):
        if not self.allowed(PHONE_KEY):
            return
        if self.headers.get("Origin") != ORIGIN:
            return self.reply(403, {"error": "not from here"})
        path, size = self.picture(), self.headers.get("Content-Length", "")
        if not path:
            return
        if not size.isdecimal():
            return self.reply(411, {"error": "no length"})
        if int(size) > MOST_EACH:
            return self.reply(413, {"error": "too big"})
        body, self.was_read = self.rfile.read(int(size)), True
        about, _, jpeg = body.partition(b"\n")
        try:
            good = len(body) == int(size) and isinstance(json.loads(about), dict) and jpeg[:3] == b"\xff\xd8\xff"
        except ValueError:
            good = False
        if not good:
            return self.reply(400, {"error": "not a picture"})
        with lock:
            if sum(f.stat().st_size for f in FOLDER.glob("*.bin")) + len(body) > MOST_TOTAL:
                return self.reply(507, {"error": "full"})
            # Write to a second file first, so a crash can't leave half a picture.
            temp = path.with_suffix(".tmp")
            with open(temp, "wb") as f:
                f.write(body)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, path)
        self.reply(201, {"ok": True})

    def do_GET(self):
        if not self.allowed(PC_KEY):
            return
        if self.path == "/pictures":
            with lock:
                files = sorted(FOLDER.glob("*.bin"))
            return self.reply(200, [{"id": f.stem, "size": f.stat().st_size, "sha256": digest(f)} for f in files])
        path = self.picture()
        if path:
            self.reply(200, path.read_bytes(), "application/octet-stream")

    def do_DELETE(self):
        if not self.allowed(PC_KEY):
            return
        path = self.picture()
        if path:
            path.unlink()
            self.reply(200, {"ok": True})

    def log_message(self, *args):
        pass


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    assert min(len(PHONE_KEY), len(PC_KEY)) >= 32 and PHONE_KEY != PC_KEY, "two different, long keys are needed"
    FOLDER.mkdir(exist_ok=True)
    for left in FOLDER.glob("*.tmp"):
        left.unlink()
    ThreadingHTTPServer(("", int(os.environ.get("PORT", 8080))), Handler).serve_forever()
