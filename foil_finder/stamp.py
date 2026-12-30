"""The holo pattern of the stamp on some reverse holos. Legend Maker's have the very Cosmos foil that ordinary holos have, so that alone doesn't tell them apart.
But the stamp at the bottom right of their picture has a pattern of its own, the same on every card. It's looked for besides the foils, in the same way: a
card's sparkles are compared with a sheet of it.

It only names the set. Which foil a card has, and where on it, is told by the foils' own sheets (locate.py), and the stamp is left out of that.

sheets/<language>/<set>.png is the pattern: what sparkles() finds there on cards with it, laid over each other (14 French ones). The stamp says the set's name, so
it's another one in each language. The other languages' can't be made yet: there's no scan of a card with it."""
from dataclasses import dataclass

import cv2
import numpy as np

from foil_finder.locate import CARD, SHEETS, evened, sparkles

SETS = {"legend-maker": "Legend Maker"}
LANGUAGES = {"fr": "French", "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese"}  # what a card's is called. English isn't said
BRIGHTEST = 3  # how strong the sparkles are where a sheet is white
WHERE = (320, 290, 615, 640)  # left, top, right, bottom of where on the card a stamp can be: at the picture's bottom right, which is lower on energy cards
SIZES = [.92, .96, 1., 1.04, 1.08]  # scans aren't all cropped the same
FRAME = (19, 11)  # how much of the stamp there is around its pattern, across and down: that's left out too when the foil is looked up
LIKE = .75  # how alike the sparkles must be. In a test with a sheet of half the cards the 7 others were .82 or more, and 2,322 cards without it .68 at the most
BLANK = .25  # how much the sparkles must differ somewhere (elsewhere it's about 1): on a blank spot anything looks alike


@dataclass
class Stamp:
    set: str  # its name
    language: str
    box: tuple[int, int, int, int]  # left, top, right, bottom on a card of CARD's size, with its frame
    score: float  # how alike, 0-1

    @property
    def title(self) -> str:
        """The set, with the card's language before it unless that's English."""
        return f"{LANGUAGES[self.language]} {self.set}" if self.language != "en" else self.set

    @property
    def rows(self) -> slice:
        return slice(self.box[1], self.box[3])

    @property
    def columns(self) -> slice:
        return slice(self.box[0], self.box[2])


def _load() -> list[tuple]:
    out = []
    for file in sorted(SHEETS.glob("*/*.png")):
        sheet = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255 * BRIGHTEST
        for size in SIZES:
            a = cv2.resize(sheet, None, fx=size, fy=size, interpolation=cv2.INTER_LINEAR)
            out.append((SETS[file.stem], file.parent.name, evened(a, np.ones_like(a))))
    return out


_sheets = _load()


def best(card: np.ndarray) -> Stamp:
    """card: a whole card, RGB → where its sparkles are most like a stamp's, even if that's not much."""
    left, top, right, bottom = WHERE
    area = np.zeros(CARD[::-1], np.float32)
    area[top:bottom, left:right] = 1
    z, ok = sparkles(card, area)
    its = evened(z, ok)[top:bottom, left:right]
    found = None
    for name, language, pattern in _sheets:
        like = cv2.matchTemplate(its, pattern, cv2.TM_CCOEFF_NORMED)
        h, w = pattern.shape
        mean, square = (cv2.boxFilter(a, -1, (w, h), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)[:like.shape[0], :like.shape[1]] for a in (its, its * its))
        like[~(np.abs(like) <= 1.001) | (square - mean * mean < BLANK)] = 0
        _, score, _, (x, y) = cv2.minMaxLoc(like)
        if found is None or score > found.score:
            across, down = FRAME
            found = Stamp(name, language, (left + x - across, top + y - down, min(left + x + w + across, CARD[0]), top + y + h + down), score)
    return found


def stamp_on(card: np.ndarray) -> Stamp | None:
    """The stamp on a card, if its pattern is there."""
    found = best(card)
    return found if found.score >= LIKE else None
