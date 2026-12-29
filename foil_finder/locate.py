"""Finds where on the foil sheet a holo card was cut from.

Wizards-era holos were printed on two foils that weren't made for Pokémon: Starlight (stars and streaks) and Cosmos (dots and discs). Each repeats
the same small tile over and over, as do the foils made for some later sets' reverse holos. So the sparkles behind a card's Pokémon tell which piece of
it the card has. Now and then two pieces of the pattern are joined, and it jumps there: then the card's other side is looked up by itself (joints()).
A card's sparkles are compared with the sheet at every place, all four ways up and mirrored (some sets have the foil's other side showing). The
comparing runs on the graphics card, through OpenCV's OpenCL (cv2.UMat); on a computer without one the same code runs on the processor.

Everything is in sheet pixels, 10 to a millimetre: a card is 630 by 880."""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

SHEETS = Path(__file__).with_name("sheets")  # <name>.png, and sheets.json with how each repeats
CARD = (630, 880)  # width, height
WINDOW = (62, 99, 570, 451)  # the picture on a Wizards card: left, top, right, bottom
LEAST = 4000  # pixels of foil to tell anything by
EDGE = 40  # how much of the repeated tile is kept to the left of and above it
STRETCH = [.985, 1., 1.015]  # scans aren't all cropped the same
OTHER_SIZES, TINY = (.89, .95, 1.05, 1.11), 3.4  # (_chance) TINY: fitting 1.8 times as well as at those is what standing out 6.2 times is elsewhere
# Where two pieces of the pattern are joined, a card fits the sheet on one side and not on the other. It's looked for in strips of this many pixels, this far
# apart: less alike than UNLIKE on average on the one side, and more than FITS on the other
STRIP, APART, UNLIKE, FITS = 48, 12, .14, .27
# The other side is found if it stands out this much, and lies the same way, moved straight away from the joint: no further along it than this (it always is)
JOINED, ALONG = 5.5, 12


def device() -> str:
    """What the comparing runs on."""
    return cv2.ocl.Device_getDefault().name() if cv2.ocl.haveOpenCL() and cv2.ocl.useOpenCL() else "the processor"


def ncc(a, b, w) -> float:
    """How alike two pictures are where w is 1: 1 the same, 0 nothing in common."""
    n = w.sum()
    if n < 50:
        return 0.
    a, b = a - (a * w).sum() / n, b - (b * w).sum() / n
    return float((a * b * w).sum() / math.sqrt(max((a * a * w).sum() * (b * b * w).sum(), 1e-9)))


def sparkles(picture: np.ndarray, area: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """picture: an RGB scan of the whole card. area: 0-1, where its foil is (without it: the whole picture window).
    → how much brighter each spot is than the foil around it, and where that's known; both the card's size."""
    img = cv2.resize(picture, CARD, interpolation=cv2.INTER_AREA if picture.shape[1] > CARD[0] else cv2.INTER_CUBIC).astype(np.float32)
    if area is None:
        area = np.zeros(CARD[::-1], np.float32)
        area[WINDOW[1]:WINDOW[3], WINDOW[0]:WINDOW[2]] = 1
    else:
        area = cv2.resize(area.astype(np.float32), CARD, interpolation=cv2.INTER_AREA)
    ok = cv2.erode((area > .6).astype(np.uint8), np.ones((9, 9))) > 0
    v, near = img.max(2), lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 17)
    calm = ok.copy()
    for _ in range(3):  # what's usual there, without the sparkles themselves
        n = np.maximum(near(calm), 1e-3)
        usual = near(v * calm) / n
        spread = np.sqrt(near((v - usual) ** 2 * calm) / n)
        calm = ok & (v < usual + 1.2 * spread)
    z = np.where(ok, np.clip((v - usual) / np.maximum(spread, 8), -1, 6), 0).astype(np.float32)
    return cv2.GaussianBlur(z, (0, 0), .8) * ok, ok.astype(np.float32)


def evened(z: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Sparkles, as strong everywhere: how much each spot is above those just around it, by how much those differ. Without this a drawing's many hard
    edges, or a glare, count for far more than the foil around them."""
    near = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 7)
    n = np.maximum(near(ok), 1e-3)
    usual = near(z * ok) / n
    return (np.clip((z - usual) / np.sqrt(np.maximum(near((z - usual) ** 2 * ok) / n, .05)), -9, 9) * ok).astype(np.float32)


@dataclass
class Sheet:
    """picture repeats every `size` pixels both ways, and also `steps` times on the way: each time size/steps down and size/steps across. A foil with a
    small repeat has it many times in its picture: again[0] times down and again[1] times across."""
    name: str
    picture: np.ndarray
    known: np.ndarray
    steps: int = 1
    turns: tuple = (0, 90, 180, 270)  # how cards can lie on it: Starlight's streaks always run across the card
    again: tuple = (1, 1)
    mirrors: bool = True  # its other side can be told from it
    tiny: bool = False  # its repeat is so small that chance is measured at other sizes of it, not at other places (search)
    within: tuple = ()  # the only part of a card that has it: left, top, right, bottom
    _spectra: tuple = field(default=None, repr=False)
    _wide: cv2.UMat = field(default=None, repr=False)
    _even: "Sheet" = field(default=None, repr=False)

    @property
    def size(self) -> int:
        return self.picture.shape[0]

    @property
    def n(self) -> int:
        """The search's tile: about half size, and a size the graphics card is quick with."""
        return cv2.getOptimalDFTSize(self.size // 2)

    def repeats(self) -> list[tuple[float, float]]:
        """How far down and across the same spot is found again, as shares of its size (the first: itself)."""
        down, across = self.again
        return [((i / self.steps + y / down) % 1, (i / self.steps + x / across) % 1) for i in range(self.steps) for y in range(down) for x in range(across)]

    def where(self, ok: np.ndarray) -> np.ndarray:
        """What's known of a card, where it can have this foil."""
        if not self.within:
            return ok
        left, top, right, bottom = self.within
        out = np.zeros_like(ok)
        out[top:bottom, left:right] = ok[top:bottom, left:right]
        return out

    def evened(self) -> "Sheet":
        """The same sheet, for a card's evened() sparkles."""
        if self._even is None:
            n, three = self.size, np.tile(self.picture.astype(np.float32), (3, 3))  # (as it repeats)
            self._even = Sheet(self.name, evened(three, np.ones_like(three))[n:2 * n, n:2 * n].copy(), self.known, self.steps, self.turns, self.again, self.mirrors, self.tiny, self.within)
        return self._even

    def spectra(self):
        if self._spectra is None:
            k = (cv2.resize(self.known.astype(np.float32), (self.n, self.n), interpolation=cv2.INTER_AREA) > .9).astype(np.float32)
            m = cv2.resize(self.picture.astype(np.float32), (self.n, self.n), interpolation=cv2.INTER_AREA) * k
            self._spectra = tuple(spectrum(x) for x in (m, k, m * m))
        return self._spectra

    def wide(self) -> cv2.UMat:
        """The tile repeated far enough for a whole card from any place on it."""
        if self._wide is None:
            far = self.size + round(max(CARD) * 1.05) + EDGE
            at = np.arange(-EDGE, far) % self.size
            self._wide = cv2.UMat(np.ascontiguousarray(self.picture[np.ix_(at, at)], np.float32))
        return self._wide

    def piece(self, place: "Place", what: np.ndarray | None = None, joints=()) -> np.ndarray:
        """The piece of the sheet at a place, as it lies on the card. joints: those the card has (Match.joints)."""
        if joints:
            out = self.piece(place, what)
            for joint in joints:
                out[joint.side] = self.piece(joint.place, what)[joint.side]
            return out
        src = self.picture if what is None else what
        x, y = np.meshgrid(np.arange(CARD[0], dtype=np.float32), np.arange(CARD[1], dtype=np.float32))
        sx, sy = place.to_sheet(x, y)
        pad = cv2.copyMakeBorder(src.astype(np.float32), 1, 1, 1, 1, cv2.BORDER_WRAP)
        return cv2.remap(pad, (np.mod(sx, self.size) + 1).astype(np.float32), (np.mod(sy, self.size) + 1).astype(np.float32), cv2.INTER_LINEAR)


@dataclass
class Place:
    """Where a card lies: its spot (x, y) is on the sheet at (left, top) + its own spot mirrored (if so), turned and stretched."""
    left: float
    top: float
    turn: int = 0  # degrees clockwise: 0, 90, 180 or 270
    mirrored: bool = False
    wide: float = 1.
    high: float = 1.

    def to_sheet(self, x, y):
        w, h = CARD[0] - 1, CARD[1] - 1
        x, y = (w - x if self.mirrored else x) * self.wide, y * self.high
        w, h = w * self.wide, h * self.high
        x, y = {0: (x, y), 90: (h - y, x), 180: (w - x, h - y), 270: (y, w - x)}[self.turn]
        return x + self.left, y + self.top


@dataclass
class Joint:
    """Where two pieces of the pattern are joined on a card."""
    down: bool  # it runs down the card, or else across it
    at: int  # how far from the card's left, or top
    after: bool  # it's the side to the right of it, or below it, that isn't where the rest of the card is, but at:
    place: Place
    jump: float  # how far the pattern jumps, in millimetres

    @property
    def side(self) -> tuple[slice, slice]:
        side = slice(self.at, None) if self.after else slice(None, self.at)
        return (slice(None), side) if self.down else (side, slice(None))


@dataclass
class Match:
    sheet: str
    place: Place
    score: float  # how alike, 0-1
    second: float  # the best of any other place on this sheet
    stands_out: float  # how many times the usual chance likeness it is above it
    sparkles: float = 0.  # the share of the card's sparkles that are on the sheet there
    joints: tuple = ()  # each Joint on the card

    @property
    def on_foil(self) -> float:
        """0-1: how sure it is that the card has this foil at all. In a test with 124 cards, the right sheet stood out 5.7 times or more, the wrong
        one 5.8 at the most."""
        return 1 / (1 + math.exp(-4 * (self.stands_out - 6.2)))

    @property
    def confidence(self) -> float:
        """0-1: how sure it is that the card is from this very place. Starlight nearly repeats within its tile, so a runner-up can be close behind:
        in the test, places less than a tenth ahead were right half the time, a fifth ahead 4 in 5, and all 313 that were over 30% ahead."""
        lead = (self.score - self.second) / max(self.score, 1e-6)
        return self.on_foil * (.5 + .5 / (1 + math.exp(-(lead - .22) / .04)))

    @property
    def verdict(self) -> str:
        c = self.confidence
        return "certain" if c >= .99 else "very likely" if c >= .9 else "likely" if c >= .6 else "unsure" if c >= .2 else "no match"


def _laid(a: np.ndarray, turn: int, mirrored: bool) -> np.ndarray:
    return np.rot90(a[:, ::-1] if mirrored else a, -(turn // 90) % 4)


def _folded(a: np.ndarray, n: int) -> np.ndarray:
    """A picture larger than the sheet's tile, folded onto one."""
    out = np.zeros((n, n), np.float32)
    for y in range(0, a.shape[0], n):
        for x in range(0, a.shape[1], n):
            part = a[y:y + n, x:x + n]
            out[:part.shape[0], :part.shape[1]] += part
    return out


def spectrum(a: np.ndarray) -> cv2.UMat:
    return cv2.dft(cv2.UMat(np.ascontiguousarray(a, np.float32)), flags=cv2.DFT_COMPLEX_OUTPUT)


def _chance(z: np.ndarray, ok: np.ndarray, sheet: Sheet, score: float) -> float:
    """The usual chance likeness of a card to a foil with a tiny repeat. That's alike at so many places that they don't tell. But a drawing or a frame that
    happens to look like it fits it as well at other sizes, and its foil only at its own: 2.4 times as well or more on ten cards with it, among them a
    picture of 172 by 240, and 1.4 at the most on 19 without."""
    elsewhere = .05 if score < .08 else sum(search(z, ok, sheet, (size,), False).score for size in OTHER_SIZES) / len(OTHER_SIZES)
    return max(elsewhere, .03) / TINY


def search(z: np.ndarray, ok: np.ndarray, sheet: Sheet, stretches=tuple(STRETCH), measured=True) -> Match:
    """The best place for a card's sparkles on a sheet: how alike they are at every one, by way of their spectra."""
    ok = sheet.where(ok)
    if ok.sum() < LEAST:
        return Match(sheet.name, Place(0, 0), 0, 0, 0)
    n, (fm, fk, fmm), tries = sheet.n, sheet.spectra(), []
    per = sheet.size / n  # sheet pixels to a pixel of the search
    slid = lambda a, b: cv2.dft(cv2.mulSpectrums(a, b, 0, conjB=True), flags=cv2.DFT_INVERSE | cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    away = lambda a, b, count: cv2.subtract(a, cv2.divide(cv2.multiply(*b), count))
    for stretch in stretches:
        shape = (round(CARD[0] / per * stretch), round(CARD[1] / per * stretch))
        k = (cv2.resize(ok, shape, interpolation=cv2.INTER_AREA) > .9).astype(np.float32)
        s = cv2.resize(z, shape, interpolation=cv2.INTER_AREA) * k
        for mirrored in (False, True)[:1 + sheet.mirrors]:
            for turn in sheet.turns:
                a, b = _laid(s, turn, mirrored), _laid(k, turn, mirrored)
                fa, fb, faa = (spectrum(_folded(x, n)) for x in (a, b, a * a))
                count = cv2.max(slid(fk, fb), 1.)
                s1, s2 = slid(fm, fb), slid(fk, fa)
                vary = cv2.multiply(away(slid(fmm, fb), (s1, s1), count), away(slid(fk, faa), (s2, s2), count))
                q = cv2.divide(away(slid(fm, fa), (s1, s2), count), cv2.sqrt(cv2.max(vary, 1.))).get()
                q[count.get() < .5 * k.sum()] = 0
                y, x = divmod(int(q.argmax()), n)
                other = q.copy()
                for down, across in sheet.repeats():  # (the same place again, where the tile repeats)
                    other[np.ix_((np.arange(-9, 10) + y + round(down * n)) % n, (np.arange(-9, 10) + x + round(across * n)) % n)] = 0
                tries.append((float(q.max()), float(other.max()), float(q.std()), x * per, y * per, turn, mirrored, stretch))
    tries.sort(reverse=True)
    score, second, spread, x, y, turn, mirrored, stretch = tries[0]
    second = max([second] + [t[0] for t in tries[1:] if (t[5], t[6]) != (turn, mirrored)])
    if sheet.tiny and measured:
        spread = _chance(z, ok, sheet, score)
    return Match(sheet.name, Place(x, y, turn, mirrored, stretch, stretch), score, second, score / max(spread, 1e-6))


def refine(z: np.ndarray, ok: np.ndarray, sheet: Sheet, m: Match) -> Match:
    """The same at full size, to half a pixel and to a tenth of a percent of stretch."""
    ok = sheet.where(ok)
    if ok.sum() < LEAST:
        return m
    ys, xs = np.nonzero(ok)
    y0, y1, x0, x1 = (int(v) for v in (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1))
    zz, kk = z[y0:y1, x0:x1], (ok[y0:y1, x0:x1] > 0).astype(np.uint8)
    n, size, wide, mask = int(kk.sum()), (x1 - x0, y1 - y0), sheet.wide(), cv2.UMat(np.ascontiguousarray(kk))
    zz = np.where(kk, zz - zz[kk > 0].mean(), 0).astype(np.float32)
    own, card = math.sqrt(float((zz * zz).sum())), cv2.UMat(zz)
    mid = (float((x0 + x1) / 2), float((y0 + y1) / 2))

    def score(p: Place) -> float:
        q = Place(p.left % sheet.size, p.top % sheet.size, p.turn, p.mirrored, p.wide, p.high)
        (ax, ay), (bx, by), (cx, cy) = (q.to_sheet(x, y) for x, y in ((x0, y0), (x0 + 1, y0), (x0, y0 + 1)))
        there = cv2.warpAffine(wide, np.float64([[bx - ax, cx - ax, ax + EDGE], [by - ay, cy - ay, ay + EDGE]]), size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        _, spread = cv2.meanStdDev(there, mask=mask)
        spread = float((spread.get() if isinstance(spread, cv2.UMat) else spread)[0, 0])
        return cv2.sumElems(cv2.multiply(card, there))[0] / max(own * spread * math.sqrt(n), 1e-6)

    def moved(p: Place, dx=0., dy=0., dw=0., dh=0.) -> Place:
        q = Place(p.left + dx, p.top + dy, p.turn, p.mirrored, p.wide + dw, p.high + dh)
        if dw or dh:  # stretched around the middle of its foil
            a, b = p.to_sheet(*mid), q.to_sheet(*mid)
            q.left, q.top = q.left + a[0] - b[0], q.top + a[1] - b[1]
        return q

    at = m.place
    best = score(at)
    for by, stretch in ((3, .006), (2, .004), (1, .002), (.5, .001)):
        for _ in range(8):
            options = [moved(at, dx, dy) for dx, dy in ((by, 0), (-by, 0), (0, by), (0, -by), (by, by), (-by, -by), (by, -by), (-by, by))]
            options += [moved(at, dw=a, dh=b) for a, b in ((stretch, 0), (-stretch, 0), (0, stretch), (0, -stretch), (stretch, stretch), (-stretch, -stretch))]
            options = [o for o in options if .96 < o.wide < 1.04 and .96 < o.high < 1.04]
            got = max((score(o), i) for i, o in enumerate(options))
            if got[0] <= best + 1e-5:
                break
            best, at = got[0], options[got[1]]
    at = Place(**{**vars(at), "left": at.left % sheet.size, "top": at.top % sheet.size})
    there = sheet.piece(at)[y0:y1, x0:x1]
    bright = (z[y0:y1, x0:x1] > 2.5) & (kk > 0)
    hit = float((cv2.dilate(there, np.ones((5, 5))) > 1.2)[bright].mean()) if bright.any() else 0.
    up = max(best, m.score) / max(m.score, 1e-6)  # (the runner-up would gain as much, so how sure it is doesn't change)
    return Match(m.sheet, at, m.score * up, m.second * up, m.stands_out, hit)


def _jump(a: Place, b: Place, at, sheet: Sheet, down: bool) -> tuple[float, float]:
    """How far the pattern jumps from a to b across a joint, and along it. at: a spot of the card."""
    (x, y), (u, v) = a.to_sheet(*at), b.to_sheet(*at)
    far, best = lambda d: (d + sheet.size / 2) % sheet.size - sheet.size / 2, None
    for lower, further in sheet.repeats():  # (where the tile repeats it's the same)
        d = far(u - x + further * sheet.size), far(v - y + lower * sheet.size)
        across, along = d if down == (a.turn in (0, 180)) else d[::-1]
        if best is None or abs(along) < abs(best[1]) - 3 or (abs(along) < abs(best[1]) + 1 and abs(across) < abs(best[0]) - 3):
            best = across, along
    return best


def joints(z: np.ndarray, ok: np.ndarray, sheet: Sheet, m: Match, find=search, tune=refine, most=3) -> Match:
    """The same match, with the joints there are on the card. find, tune: what search() and refine() are done with."""
    if m.on_foil < .5:
        return m
    ok = sheet.where(ok)
    found, there = [], sheet.piece(m.place)
    before = ncc(z, there, ok)
    while len(found) < most:
        best = None
        for down in (False, True):
            strip = lambda a: np.s_[:, a:a + STRIP] if down else np.s_[a:a + STRIP]
            starts = [a for a in range(0, ok.shape[down] - STRIP, APART) if ok[strip(a)].sum() > 2500]
            fits = np.array([ncc(z[strip(a)], there[strip(a)], ok[strip(a)]) for a in starts])
            for i in range(2, len(fits) - 1):
                one, other = fits[:i].mean(), fits[i:].mean()
                if min(one, other) < UNLIKE and max(one, other) > FITS and (best is None or abs(one - other) > best[0]):
                    best = abs(one - other), down, starts[i] + STRIP // 2, bool(one > other)
        if best is None:
            break
        _, down, at, after = best
        side = Joint(down, at + (10 if after else -10), after, m.place, 0).side
        its = np.zeros_like(ok)
        its[side] = ok[side]
        if its.sum() < 9000:
            break
        q = find(z * its, its, sheet)
        if q.stands_out < JOINED or (q.place.turn, q.place.mirrored) != (m.place.turn, m.place.mirrored):
            break
        q = tune(z * its, its, sheet, q)
        ys, xs = np.nonzero(its)
        middle = xs.mean(), ys.mean()
        across, along = _jump(m.place, q.place, middle, sheet, down)
        its_own = sheet.piece(q.place)
        if abs(along) > ALONG or abs(across) < 4 or ncc(z, its_own, its) < FITS:
            break
        # exactly where: up to there the card is more like the one piece, and from there on more like the other
        even = lambda p: (p - p[ok > 0].mean()) / max(p[ok > 0].std(), 1e-6)
        better = (z * (even(its_own) - even(there)) * ok).sum(axis=0 if down else 1)
        gains = np.append(0, np.cumsum(better)) * (-1 if after else 1)
        lo, hi = max(at - 2 * STRIP, 0), min(at + 2 * STRIP, len(better))
        joint = Joint(down, lo + int(gains[lo:hi + 1].argmax()), after, q.place, float(across) / 10)
        joined = there.copy()
        joined[joint.side] = its_own[joint.side]
        if ncc(z, joined, ok) < ncc(z, there, ok) + .02:
            break
        found.append(joint)
        there = joined
    if not found:
        return m
    up = max(ncc(z, there, ok) / max(before, 1e-6), 1)
    return Match(m.sheet, m.place, min(m.score * up, 1), min(m.second * up, 1), m.stands_out, m.sparkles, tuple(found))


def load_sheets() -> list[Sheet]:
    out = []
    for name, about in json.loads((SHEETS / "sheets.json").read_text(encoding="utf-8")).items():
        a = np.asarray(cv2.imdecode(np.frombuffer((SHEETS / f"{name}.png").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)).astype(np.float32)
        out.append(Sheet(name, a / 255 * about["brightest"], np.ones_like(a), about["steps"], tuple(about.get("turns", (0, 90, 180, 270))),
                         tuple(about.get("again", (1, 1))), about.get("mirrors", True), about.get("tiny", False), tuple(about.get("within", ()))))
    return out


def locate(picture: np.ndarray, sheets: list[Sheet], area: np.ndarray | None = None) -> list[Match]:
    """The best place on each sheet, the best first. area: where the card's foil is."""
    z, ok = sparkles(picture, area)
    found = sorted((refine(z, ok, s, search(z, ok, s)) for s in sheets), key=lambda m: -m.confidence * 10 - m.score)
    sheet = next(s for s in sheets if s.name == found[0].sheet)
    return [joints(evened(z, ok), ok, sheet.evened(), found[0]), *found[1:]]


def locate_in(cards: list[tuple[np.ndarray, np.ndarray | None]], sheets: list[Sheet]) -> tuple[list[Match], int]:
    """The same for a card of which it isn't known where its foil is, only where it may be. cards: its picture and an area, for each of those: the
    artwork can be in that too. → the matches where the foil is found, and which of cards that is."""
    best = None
    for i, (picture, area) in enumerate(cards):
        z, ok = sparkles(picture, area)
        even = evened(z, ok)
        found = [search(even, ok, s.evened()) for s in sheets]
        top = max(m.stands_out for m in found)
        if best is None or top > best[0]:
            best = top, i, found, z, even, ok
        if max(m.on_foil for m in found) > .99:
            break
    _, i, found, z, even, ok = best
    out = []
    for s, m in zip(sheets, found):
        m = joints(even, ok, s.evened(), refine(even, ok, s.evened(), m))
        bright = (z > 2.5) & (ok > 0)
        m.sparkles = float((cv2.dilate(s.piece(m.place, joints=m.joints), np.ones((5, 5))) > 1.2)[bright].mean()) if bright.any() else 0.
        out.append(m)
    return sorted(out, key=lambda m: -m.confidence * 10 - m.score), i
