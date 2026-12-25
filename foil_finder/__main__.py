"""Foil finder: shows where on the foil sheet a Wizards-era holo card was cut from, and how sure that is.

    python -m foil_finder                      opens it in the browser
    python -m foil_finder base1-4 photo.png    prints it, for TCGdex card ids or pictures of cards (a photo is cropped to the card)
    python -m foil_finder --no-browser         only starts it

Phones on the same network can open it too, to take a photo of a card; it keeps no pictures. Another site can link to a card here (/?card=base1-4),
and ask whether it's running and which sets it knows (/about): see README.md."""
import base64
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from foil_finder.crop import card_in
from foil_finder.locate import CARD, WINDOW, device, load_sheets, locate

PORT = int(os.environ.get("FOIL_FINDER_PORT", "3210"))
PAGE = Path(__file__).with_name("page.html")
SERIES = {"base1": "base", "base2": "base", "base3": "base", "base4": "base", "base5": "base", "basep": "base", "gym1": "gym", "gym2": "gym",
          "neo1": "neo", "neo2": "neo", "neo3": "neo", "neo4": "neo", "lc": "lc"}
SETS = {"base1": "Base Set", "base2": "Jungle", "base3": "Fossil", "base4": "Base Set 2", "base5": "Team Rocket", "basep": "Wizards promos", "gym1": "Gym Heroes",
        "gym2": "Gym Challenge", "neo1": "Neo Genesis", "neo2": "Neo Discovery", "neo3": "Neo Revelation", "neo4": "Neo Destiny", "lc": "Legendary Collection"}
MOST = 30_000_000  # bytes a picture can have
sheets = load_sheets()
one_at_a_time = threading.Lock()  # on the graphics card


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=25) as r:
        return r.read()


def scan_of(card: str) -> bytes:
    name, _, number = card.partition("-")
    if name not in SERIES or not re.fullmatch(r"\w{1,6}", number):
        raise ValueError(f'"{card}" isn\'t a Wizards-era card id, such as base1-4')
    return fetch(f"https://assets.tcgdex.net/en/{SERIES[name]}/{name}/{number}/high.webp")


def read(data: bytes) -> np.ndarray:
    """The card in a picture: found in a photo, or the whole picture where that's the card."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # (turned as the camera says)
    if img is None:
        raise ValueError("that isn't a picture I can read")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if (card := card_in(img)) is not None:
        return card
    if .96 < img.shape[1] / img.shape[0] / (CARD[0] / CARD[1]) < 1.04:
        return img
    raise ValueError("I can't see a whole card in that picture. Lay it flat on something plain, with all four edges showing")


def address() -> str:
    """This computer's address on the local network, or nothing."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))  # picks the outgoing network; nothing is sent
            return s.getsockname()[0]
    except OSError:
        return ""


def as_url(img: np.ndarray, kind=".webp") -> str:
    ok, buf = cv2.imencode(kind, img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_WEBP_QUALITY, 88])
    return f"data:image/{kind[1:]};base64," + base64.b64encode(buf.tobytes()).decode()


def shown(a: np.ndarray) -> np.ndarray:
    return (np.clip(a / 4, 0, 1) * 255).astype(np.uint8)


def find(data: bytes, scan=False) -> dict:
    started = time.time()
    img = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) if scan else read(data)
    with one_at_a_time:
        matches, (x0, y0, x1, y1) = locate(img, sheets), WINDOW
    card = cv2.resize(img, CARD, interpolation=cv2.INTER_AREA if img.shape[1] > CARD[0] else cv2.INTER_CUBIC)
    out = []
    for m in matches:
        sheet, p = next(s for s in sheets if s.name == m.sheet), m.place
        w, h = CARD
        corners = lambda box: [[float(v) for v in p.to_sheet(x, y)] for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3]))]
        piece = shown(sheet.piece(p))[y0:y1, x0:x1]
        glow = cv2.addWeighted(card[y0:y1, x0:x1], .45, np.dstack([piece, (piece * .25).astype(np.uint8), (piece * .8).astype(np.uint8)]), 1, 0)
        out.append({"sheet": m.sheet, "confidence": m.confidence, "onFoil": m.on_foil, "verdict": m.verdict, "match": m.score, "second": m.second, "standsOut": m.stands_out,
                    "sparkles": m.sparkles, "left": p.left / 10, "top": p.top / 10, "turn": p.turn, "mirrored": bool(p.mirrored), "wide": p.wide, "high": p.high,
                    "size": sheet.size, "steps": sheet.steps, "card": corners((0, 0, w - 1, h - 1)), "window": corners((x0, y0, x1, y1)), "piece": as_url(piece), "overlay": as_url(glow)})
    return {"card": as_url(card), "art": as_url(card[y0:y1, x0:x1]), "matches": out, "seconds": time.time() - started, "device": device()}


class Handler(BaseHTTPRequestHandler):
    def answer(self, body: bytes, kind: str, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, make):
        try:
            self.answer(json.dumps(make()).encode(), "application/json")
        except Exception as err:
            text = "TCGdex has no picture of that card" if getattr(err, "code", 0) == 404 else str(err)
            self.answer(json.dumps({"error": text}).encode(), "application/json", 400)

    def here(self) -> bool:
        """Only this tool's own page may ask (not another site open in the same browser)."""
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
        return host in {f"{name}:{PORT}" for name in ("localhost", "127.0.0.1", address()) if name} and (not origin or origin == f"http://{host}")

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        if not self.here():
            self.answer(b"", "text/plain", 403)
        elif url.path == "/":
            self.answer(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path.startswith("/sheet/") and (s := next((s for s in sheets if s.name == url.path[7:]), None)):
            self.answer(cv2.imencode(".png", shown(s.picture))[1].tobytes(), "image/png")
        elif url.path == "/about":
            self.reply(lambda: {"name": "foil-finder", "sets": list(SETS)})
        elif url.path == "/phone":
            self.reply(lambda: {"address": f"http://{address()}:{PORT}" if address() else ""})
        elif url.path == "/find":
            self.reply(lambda: find(scan_of(q.get("id", "")), scan=True))
        elif url.path == "/search":
            def cards():
                found = json.loads(fetch("https://api.tcgdex.net/v2/en/cards?" + urllib.parse.urlencode({"name": q.get("name", "")[:60]})))
                return [{"id": c["id"], "name": c["name"], "set": SETS[c["id"].rpartition("-")[0]], "number": c["localId"], "image": c["image"] + "/low.webp"}
                        for c in found if c["id"].rpartition("-")[0] in SETS and c.get("image")]
            self.reply(cards)
        else:
            self.answer(b"", "text/plain", 404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not self.here() or self.path != "/find" or not 0 < size < MOST:
            self.answer(b"", "text/plain", 403)
            return
        data = self.rfile.read(size)
        self.reply(lambda: find(data))

    def log_message(self, *_):
        pass


def main():
    asked = [a for a in sys.argv[1:] if a != "--no-browser"]
    if asked:
        for what in asked:
            try:
                img = read(Path(what).read_bytes()) if Path(what).is_file() else cv2.cvtColor(cv2.imdecode(np.frombuffer(scan_of(what), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                for m in locate(img, sheets):
                    p = m.place
                    print(f"{what:12} {m.sheet:10} {m.confidence:6.1%} {m.verdict:12} this foil {m.on_foil:6.1%}, match {m.score:.2f}, next best {m.second:.2f}, {m.stands_out:4.1f}x chance, sparkles {m.sparkles:4.0%}"
                          f"  at {p.left / 10:5.1f} mm across, {p.top / 10:5.1f} mm down, turned {p.turn}{', mirrored' if p.mirrored else ''}")
            except Exception as err:
                print(f"{what:12} {err}")
        return
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"Foil finder: http://localhost:{PORT}, and on a phone on the same network http://{address()}:{PORT} (Ctrl+C stops it)")
    if "--no-browser" not in sys.argv:
        threading.Timer(.5, webbrowser.open, [f"http://localhost:{PORT}"]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
