"""Foil finder: shows where on the foil sheet a holo card (Base Set to Arceus) was cut from, and how sure that is.

    python -m foil_finder                      opens it in the browser
    python -m foil_finder base1-4 photo.png    prints it, for TCGdex card ids or pictures of cards (a photo is cropped to the card)
    python -m foil_finder --no-browser         only starts it

Phones on the same network can open it too, to take a photo of a card; it only keeps a picture when
you press the button for that (in photos/). Another site can link to a card here (/?card=base1-4),
and ask whether it's running and which sets it knows (/about): see README.md."""
import base64
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from foil_finder.artwork import artwork
from foil_finder.crop import card_in
from foil_finder.locate import CARD, WINDOW, device, load_sheets, locate_in
from foil_finder.stamp import Stamp, stamp_on

PORT = int(os.environ.get("FOIL_FINDER_PORT", "3210"))
PAGE = Path(__file__).with_name("page.html")
PHOTOS = Path(__file__).resolve().parent.parent / "photos"  # those kept with the page's button, to see why they fail
SETS = {"base1": "Base Set", "base2": "Jungle", "base3": "Fossil", "base4": "Base Set 2", "base5": "Team Rocket", "basep": "Wizards promos", "gym1": "Gym Heroes",
        "gym2": "Gym Challenge", "neo1": "Neo Genesis", "neo2": "Neo Discovery", "neo3": "Neo Revelation", "neo4": "Neo Destiny", "si1": "Southern Islands",
        "lc": "Legendary Collection", "ecard1": "Expedition", "ecard2": "Aquapolis", "ecard3": "Skyridge",
        "ex1": "Ruby & Sapphire", "ex2": "Sandstorm", "ex3": "Dragon", "ex4": "Team Magma vs Team Aqua", "ex5": "Hidden Legends", "ex6": "FireRed & LeafGreen",
        "ex7": "Team Rocket Returns", "ex8": "Deoxys", "ex9": "Emerald", "ex10": "Unseen Forces", "ex11": "Delta Species", "ex12": "Legend Maker",
        "ex13": "Holon Phantoms", "ex14": "Crystal Guardians", "ex15": "Dragon Frontiers", "ex16": "Power Keepers", "np": "Nintendo promos",
        "dp1": "Diamond & Pearl", "dp2": "Mysterious Treasures", "dp3": "Secret Wonders", "dp4": "Great Encounters", "dp5": "Majestic Dawn", "dp6": "Legends Awakened",
        "dp7": "Stormfront", "dpp": "Diamond & Pearl promos", "pl1": "Platinum", "pl2": "Rising Rivals", "pl3": "Supreme Victors", "pl4": "Arceus"}
SERIES = {"si1": "neo", "np": "pop"} | {s: re.match("[a-z]+", s)[0] for s in SETS if s not in ("si1", "np", "basep", "dpp")} | {"basep": "base", "dpp": "dp"}  # TCGdex's folder
# Where a card's foil can be: left, top, right, bottom, and what in it isn't foil
PLACES = {
    "picture": (WINDOW, None),
    "around": ((30, 30, 600, 850), (45, 88, 585, 472)),  # a reverse holo's: the card inside its yellow border, but not its picture with the frame
    "e-card": ((66, 108, 606, 424), None),  # the picture on Expedition's, Aquapolis' and Skyridge's cards
    "ex": ((52, 88, 578, 405), None),  # the picture on the EX sets' cards, and most of it on the Diamond & Pearl to Arceus ones
}
MOST = 30_000_000  # bytes a picture can have
sheets = load_sheets()
one_at_a_time = threading.Lock()  # on the graphics card


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=25) as r:
        return r.read()


def scan_of(card: str) -> bytes:
    name, _, number = card.partition("-")
    if name not in SERIES or not re.fullmatch(r"\w{1,6}", number):
        raise ValueError(f'"{card}" isn\'t the id of a card from a set I know, such as base1-4')
    for spelled in dict.fromkeys((number, number.upper(), number.lower())):  # (H1, but 50a)
        try:
            return fetch(f"https://assets.tcgdex.net/en/{SERIES[name]}/{name}/{spelled}/high.webp")
        except urllib.error.HTTPError as err:
            missing = err
    raise missing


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
    ok, buf = cv2.imencode(kind, img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA if img.shape[2] == 4 else cv2.COLOR_RGB2BGR), [cv2.IMWRITE_WEBP_QUALITY, 88])
    return f"data:image/{kind[1:]};base64," + base64.b64encode(buf.tobytes()).decode()


PINK = (255, 45, 210)
FAINT, LIT = .15, .5  # how bright a spot of the foil is where its sparkles begin to show over the card, and where they show fully


def repeat(sheet) -> list[float] | None:
    """How many millimetres down and across a foil with a small repeat is the same again."""
    return [round(sheet.size / n / 10, 1) for n in sheet.again] if sheet.again != (1, 1) else None


def shown(a: np.ndarray) -> np.ndarray:
    return (np.clip(a / 4, 0, 1) * 255).astype(np.uint8)


def look(img: np.ndarray) -> tuple[list, str, Stamp | None]:
    """→ the best place on each sheet, where on the card the foil is (one of PLACES), and the stamp whose holo pattern it has too, if any (then it's a reverse holo)."""
    areas, stamp = [], stamp_on(img)
    for foil, but in PLACES.values():
        area = np.zeros(CARD[::-1], np.float32)
        area[foil[1]:foil[3], foil[0]:foil[2]] = 1
        if but:
            area[but[1]:but[3], but[0]:but[2]] = 0
        if stamp:  # (it's printed over the foil)
            area[stamp.rows, stamp.columns] = 0
        areas.append(area)
    matches, i = locate_in([(img, area) for area in areas], sheets)
    return matches, list(PLACES)[i if matches[0].on_foil >= .9 else 0], stamp  # (nothing's found: the picture is shown)


def find(data: bytes, scan=False) -> dict:
    started = time.time()
    img = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) if scan else read(data)
    with one_at_a_time:
        matches, where, stamp = look(img)
    (x0, y0, x1, y1), but = PLACES[where]
    card = cv2.resize(img, CARD, interpolation=cv2.INTER_AREA if img.shape[1] > CARD[0] else cv2.INTER_CUBIC)
    only = artwork(card) if where != "around" else None  # (a reverse holo's foil is around its artwork)
    rows, columns, its = only or (slice(y0, y1), slice(x0, x1), np.ones((y1 - y0, x1 - x0), np.uint8))
    cut = lambda a: np.dstack([a[rows, columns] if a.ndim == 3 else cv2.cvtColor(a[rows, columns], cv2.COLOR_GRAY2RGB), np.where(its, 255, 0).astype(np.uint8)])  # (see-through outside the artwork)
    out = []
    for m in matches:
        sheet, p = next(s for s in sheets if s.name == m.sheet), m.place
        w, h = CARD
        corners = lambda box, p=p: [[float(v) for v in p.to_sheet(x, y)] for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3]))]
        piece = shown(sheet.piece(p, joints=m.joints))
        if but:
            piece[but[1]:but[3], but[0]:but[2]] = 0
        over = piece.copy()
        if stamp:
            over[stamp.rows, stamp.columns] = 0
        lit = np.clip((over[rows, columns] / 255 - FAINT) / (LIT - FAINT), 0, 1) * its
        glow = np.dstack([np.full(its.shape, v, np.uint8) for v in PINK] + [(lit * 255).astype(np.uint8)])  # only the sparkles: what's dark is see-through
        out.append({"sheet": m.sheet, "confidence": m.confidence, "onFoil": m.on_foil, "verdict": m.verdict, "match": m.score, "second": m.second, "standsOut": m.stands_out,
                    "sparkles": m.sparkles, "left": p.left / 10, "top": p.top / 10, "turn": p.turn, "mirrored": bool(p.mirrored), "wide": p.wide, "high": p.high,
                    "size": sheet.size, "steps": sheet.steps, "repeat": repeat(sheet), "card": corners((0, 0, w - 1, h - 1)), "window": corners((x0, y0, x1, y1)),
                    "joints": [{"down": j.down, "at": j.at / 10, "after": j.after, "jump": abs(j.jump), "left": j.place.left / 10, "top": j.place.top / 10,
                                "card": corners((0, 0, w - 1, h - 1), j.place)} for j in m.joints], "piece": as_url(cut(piece)), "sparkles_only": as_url(glow)})
    return {"card": as_url(card), "art": as_url(cut(card)), "matches": out, "where": where, "stamp": {"title": stamp.title, "set": stamp.set, "language": stamp.language, "score": stamp.score} if stamp else None, "seconds": time.time() - started, "device": device()}


def keep(data: bytes) -> dict:
    """Saves a photo, as the page's button asks."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("that isn't a picture I can read")
    PHOTOS.mkdir(exist_ok=True)
    name = f"{time.strftime('%Y-%m-%d %H.%M.%S')}-{time.time_ns() % 1000:03}.jpg"
    if not cv2.imwrite(str(PHOTOS / name), img, [cv2.IMWRITE_JPEG_QUALITY, 97]):
        raise ValueError("the photo couldn't be written")
    print(f"Kept {name}", flush=True)
    return {"name": name}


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
        if not self.here() or self.path not in ("/find", "/keep") or not 0 < size < MOST:
            self.answer(b"", "text/plain", 403)
            return
        data = self.rfile.read(size)
        self.reply(lambda: keep(data) if self.path == "/keep" else find(data))

    def log_message(self, *_):
        pass


def percent(v: float) -> str:
    return "over 99.9%" if v > .999 else "under 0.1%" if v < .001 else f"{v:.1%}"


MEANING = """What the numbers mean
  Sure          first that the card has this foil at all, then that it was cut from this exact spot on it
  Way round     how the card lies next to our picture of the foil, clockwise. Which way up the foil was made isn't known, so 0 isn't more right than another
  Likeness      how alike the card's sparkles and the foil's are, from 0 to 1. The artwork hides much of the foil, so even a perfect find stays well
                below 1. A wrong foil gets about 0.07
  Runner-up     the likeness of the next best spot. The bigger the gap between the two, the surer the exact spot
  Above chance  how many times higher the likeness is than a random spot would get. The right foil is usually well above 6x, a wrong one below it
  Shared        how many of the card's bright spots are on the foil too. More than half are even on a wrong foil, so it isn't used for the answer"""


def report(what: str, matches: list, where: str, stamp: Stamp | None = None) -> str:
    """The answer in words, and then the numbers behind it. The page's `outcome` tells the same cases apart."""
    best, called = matches[0], lambda m: m.sheet.replace("-", " ").title()
    foil = called(best)
    if best.on_foil >= .9:
        spot = "exact spot found" if best.confidence >= .9 else "exact spot uncertain"
        said = f"{foil} foil ({percent(best.on_foil)} sure){', around the picture (a reverse holo)' if where == 'around' else ''}, {spot} ({percent(best.confidence)} sure)"
    elif best.confidence >= .2:
        said = f"possibly {foil} foil ({percent(best.on_foil)} sure). A sharper picture may settle it"
    else:
        said = "no match with any of the foils. It may not be a holo, may have another foil, or the picture doesn't show its sparkles well"
        if stamp:  # (it tells the set, but only the pattern tells the foil)
            said = "its foil isn't recognised. It may have another foil, or the picture doesn't show its sparkles well"
    if stamp:
        said = f"{stamp.title} reverse holo, by the holo pattern of its stamp ({stamp.score:.2f} alike); {said}"
    lines = [f"{what}: {said}"]
    if best.on_foil >= .9 or best.confidence >= .2:
        p = best.place
        lines.append(f"  Best spot: {p.left / 10:.1f} mm across and {p.top / 10:.1f} mm down in the foil's repeating pattern, "
                     f"way round {p.turn} degrees{', mirrored' if p.mirrored else ''}")
        if every := repeat(next(s for s in sheets if s.name == best.sheet)):
            lines.append(f"  The pattern is the same again every {every[0]} mm down and {every[1]} mm across")
        lines += [f"  Joint: the pattern jumps {abs(j.jump):.1f} mm at {j.at / 10:.0f} mm from the card's {'left' if j.down else 'top'}" for j in best.joints]
    lines += [f"  {called(m):14} likeness {m.score:.2f}, runner-up {m.second:.2f}, above chance {m.stands_out:.1f}x, shared {m.sparkles:.0%}" for m in matches]
    return "\n".join(lines) + "\n"


def main():
    asked = [a for a in sys.argv[1:] if a != "--no-browser"]
    if asked:
        found = False
        for what in asked:
            try:
                img = read(Path(what).read_bytes()) if Path(what).is_file() else cv2.cvtColor(cv2.imdecode(np.frombuffer(scan_of(what), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                print(report(what, *look(img)))
                found = True
            except Exception as err:
                print(f"{what}: {err}\n")
        if found:
            print(MEANING)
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
