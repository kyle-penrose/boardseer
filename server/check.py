"""Checks the picture server's rules on a copy running on this PC.

Usage: python server/check.py
"""
import http.client
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PORT, HERE = 8781, "https://kyle-penrose.github.io"
PHONE, PC = "p" * 40, "c" * 40
PICTURE = b'{"kind": "auto"}\n\xff\xd8\xff' + os.urandom(50_000)


def call(method, path, key=None, body=None, origin=None, headers={}):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    h = dict(headers)
    if key:
        h["Authorization"] = f"Bearer {key}"
    if origin:
        h["Origin"] = origin
    c.request(method, path, body, h)
    r = c.getresponse()
    return r.status, r.read(), r.headers


def expect(what, status, wanted):
    print("ok  " if status == wanted else "BAD ", what, status)
    return status == wanted


with tempfile.TemporaryDirectory() as folder:
    env = {**os.environ, "FOLDER": folder, "PORT": str(PORT), "PHONE_KEY": PHONE, "PC_KEY": PC, "MOST_EACH": "60000", "MOST_TOTAL": "110000"}
    server = subprocess.Popen([sys.executable, str(Path(__file__).with_name("main.py"))], env=env)
    try:
        for _ in range(50):
            try:
                call("GET", "/")
                break
            except OSError:
                time.sleep(0.1)
        add = lambda name, key=PHONE, body=PICTURE, origin=HERE: call("POST", f"/pictures/{name}", key, body, origin)[0]
        good = [
            expect("no key", add("picture-1", None), 401),
            expect("wrong key", add("picture-1", "x" * 40), 401),
            expect("PC key can't add", add("picture-1", PC), 401),
            expect("another website", add("picture-1", origin="https://example.com"), 403),
            expect("too big", add("picture-1", body=PICTURE + bytes(20_000)), 413),
            expect("not a picture", add("picture-1", body=b"{}\nhello"), 400),
            expect("bad name", add("..%2f..%2fmain"), 404),
            expect("bad name 2", add("../../main.py"), 404),
            expect("nothing was kept", len(json.loads(call("GET", "/pictures", PC)[1])), 0),
            expect("added", add("picture-1"), 201),
            expect("same one again", add("picture-1"), 201),
            expect("second", add("picture-2"), 201),
            expect("full", add("picture-3"), 507),
            expect("phone can't list", call("GET", "/pictures", PHONE)[0], 401),
            expect("phone can't look", call("GET", "/pictures/picture-1", PHONE)[0], 401),
            expect("phone can't delete", call("DELETE", "/pictures/picture-1", PHONE)[0], 401),
            expect("listed", len(json.loads(call("GET", "/pictures", PC)[1])), 2),
            expect("comes back identical", call("GET", "/pictures/picture-1", PC)[1] == PICTURE, True),
            expect("deleted", call("DELETE", "/pictures/picture-1", PC)[0], 200),
            expect("gone", call("GET", "/pictures/picture-1", PC)[0], 404),
            expect("browser asks first", call("OPTIONS", "/pictures/picture-1", origin=HERE)[0], 204),
            expect("other site asks first", call("OPTIONS", "/pictures/picture-1", origin="https://example.com")[0], 403),
        ]
    finally:
        server.kill()
        server.wait()
print("all good" if all(good) else "SOMETHING IS WRONG")
sys.exit(not all(good))
