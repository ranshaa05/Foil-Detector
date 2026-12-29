"""Finds a card in a photo, and gives it cut out, straightened and the right way up.

Rectangles are found by their edges, in several ways. The one that's the card is the one where the picture's frame then is where it should be
on a Wizards card or one of the EX sets, in one of the four ways up: that also rules out a sleeve, the table, or the card's own inner frame. Its sides are then followed closely, as a degree
off would already be a millimetre of foil. An upside-down card's text can pass for the picture, so which way up it is, is then told from the whole card (upright)."""
from pathlib import Path

import cv2
import numpy as np

W, H = 630, 880  # as in locate.py
FRAMES = (62, 99, 570, 451), (46, 82, 584, 411)  # the picture on a Wizards card, and on one of the EX sets: left, top, right, bottom
INSIDE = 26  # the yellow border's width: an outline found around its inside is widened by this
CROPPED = .04  # if the card's outline is this near to that of a picture with a card's proportions, or nearer (a share of its height), the picture is the card
LONGEST = 1000  # the size outlines are looked for at
WAY_UP = Path(__file__).with_name("way_up.png")  # where cards have more detail than they have upside down: an average of 445 cards' scans, by era
_eras = None


def _ordered(q: np.ndarray) -> np.ndarray:
    """Corners clockwise, from the one nearest to the top left."""
    q = q.reshape(4, 2).astype(np.float32)
    mid = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - mid[1], q[:, 0] - mid[0]))]
    return np.roll(q, -int(q.sum(1).argmin()), 0)


def _sides(q):
    return [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]


def _like_a_card(q, area) -> bool:
    a, b, c, d = _sides(q)
    if min(a, b, c, d) < 60 or max(a, c) > 1.35 * min(a, c) or max(b, d) > 1.35 * min(b, d):
        return False
    ratio = (a + c) / (b + d)
    return 1.15 < max(ratio, 1 / ratio) < 1.7 and cv2.contourArea(q) > .06 * area and cv2.isContourConvex(q.reshape(-1, 1, 2))


def _outlines(img: np.ndarray) -> list[np.ndarray]:
    """Everything with four straight sides and about a card's proportions."""
    lab, area, found = cv2.cvtColor(img, cv2.COLOR_RGB2LAB), img.shape[0] * img.shape[1], []
    masks, soft = [], cv2.bilateralFilter(lab, 7, 40, 7)
    for low, high in ((20, 60), (40, 120), (80, 200)):
        edges = np.max([cv2.Canny(soft[..., i], low, high) for i in range(3)], axis=0)
        masks += [cv2.dilate(edges, np.ones((k, k), np.uint8)) for k in (3, 7)]
    # what isn't like the photo's edges, i.e. the table
    rim = np.concatenate([soft[:12].reshape(-1, 3), soft[-12:].reshape(-1, 3), soft[:, :12].reshape(-1, 3), soft[:, -12:].reshape(-1, 3)]).astype(np.float32)
    _, _, tables = cv2.kmeans(rim, 3, None, (3, 20, .5), 2, cv2.KMEANS_PP_CENTERS)
    away = np.min([np.linalg.norm(soft.astype(np.float32) - t, axis=2) for t in tables], axis=0).clip(0, 255).astype(np.uint8)
    masks += [cv2.morphologyEx((away > t).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) for t in (cv2.threshold(away, 0, 255, cv2.THRESH_OTSU)[0], 18, 30)]
    yellow = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_RGB2HSV), (17, 90, 90), (36, 255, 255))
    masks.append(cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    for mask in masks:
        for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) < .06 * area:
                continue
            hull = cv2.convexHull(c)
            for part in (.02, .04, .07):
                q = cv2.approxPolyDP(hull, part * cv2.arcLength(hull, True), True)
                if len(q) == 4:
                    break
            q = _ordered(q if len(q) == 4 else cv2.boxPoints(cv2.minAreaRect(hull)))
            if _like_a_card(q, area) and not any(np.abs(q - f).max() < 4 for f in found):
                found.append(q)
    return found


def _widened(q: np.ndarray) -> np.ndarray:
    """The card around an outline of its inner frame."""
    box = np.float32([[INSIDE, INSIDE], [W - INSIDE, INSIDE], [W - INSIDE, H - INSIDE], [INSIDE, H - INSIDE]])
    if _sides(q)[0] > _sides(q)[1]:
        box = np.float32([[INSIDE, INSIDE], [H - INSIDE, INSIDE], [H - INSIDE, W - INSIDE], [INSIDE, W - INSIDE]])
    size = (H, W) if _sides(q)[0] > _sides(q)[1] else (W, H)
    whole = np.float32([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]])
    return cv2.perspectiveTransform(whole[None], cv2.getPerspectiveTransform(box, q))[0]


def _cut(img: np.ndarray, q: np.ndarray, part: float = 1.) -> np.ndarray:
    size = (round(W * part), round(H * part))
    to = np.float32([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, to), size, flags=cv2.INTER_AREA if part < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _framed(card: np.ndarray) -> float:
    """How clearly a cut-out card (half size) has the picture's frame where it should be, and nothing like it elsewhere."""
    lab = cv2.GaussianBlur(cv2.cvtColor(card, cv2.COLOR_RGB2LAB), (0, 0), 1).astype(np.float32)
    down, across = np.abs(np.diff(lab, axis=0)).sum(2), np.abs(np.diff(lab, axis=1)).sum(2)
    best, fits = lambda line, at: line[max(at - 5, 0):at + 6].max() / (line.mean() + 1.5), []
    for l, t, r, b in FRAMES:
        l, t, r, b = l // 2, t // 2, r // 2, b // 2
        rows, cols = np.median(down[:, l + 20:r - 20], 1), np.median(across[t + 15:b - 15], 0)
        fits.append(sum(min(v, 6) for v in (best(rows, t), best(rows, b), best(cols, l), best(cols, r)))
                    + sum(min(best(cols, at), 3) for at in (INSIDE // 2, len(cols) - INSIDE // 2)) / 2)
    # the yellow border is as wide on every side, and yellow
    hsv = cv2.cvtColor(card, cv2.COLOR_RGB2HSV)
    ring = np.concatenate([hsv[4:9, 20:-20].reshape(-1, 3), hsv[-9:-4, 20:-20].reshape(-1, 3), hsv[20:-20, 4:9].reshape(-1, 3), hsv[20:-20, -9:-4].reshape(-1, 3)])
    yellow = float(((ring[:, 0] > 14) & (ring[:, 0] < 38) & (ring[:, 1] > 70)).mean())
    return max(fits) + 5 * yellow


def _followed(img: np.ndarray, q: np.ndarray, reach: float) -> np.ndarray:
    """The outline moved onto the card's real edge: on each side, the strongest edge near it at many spots, and the line most of them agree on."""
    lab = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2LAB), (0, 0), 1.2).astype(np.float32)
    mid, lines, steps = q.mean(0), [], np.arange(-reach, reach + .01, .5, dtype=np.float32)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        way = (b - a) / max(np.linalg.norm(b - a), 1e-6)
        out = np.float32([way[1], -way[0]])
        out = out if np.dot(out, a - mid) > 0 else -out
        spots = a + (b - a) * np.linspace(.07, .93, 90, dtype=np.float32)[:, None]  # (its corners are round)
        xy = spots[:, None] + steps[None, :, None] * out
        near = cv2.remap(lab, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        jump = np.linalg.norm(near[:, 4:] - near[:, :-4], axis=2)
        # the outermost clear edge: the card's own, and not the inside of its yellow border
        clear = jump > np.maximum(.55 * jump.max(1, keepdims=True), 8)
        last = jump.shape[1] - 1 - clear[:, ::-1].argmax(1)
        at = np.array([lo + jump[k, lo:last[k] + 1].argmax() for k, lo in enumerate(np.maximum(last - 4, 0))])
        points = (spots + (steps[at] + 1)[:, None] * out)[clear.any(1)]
        if len(points) < 25:
            lines.append((a, way))
            continue
        most, line = -1, (a, way)
        rng = np.random.default_rng(3)
        for _ in range(150):
            j, k = rng.choice(len(points), 2, replace=False)
            d = points[k] - points[j]
            size = np.linalg.norm(d)
            if size < .3 * np.linalg.norm(b - a) or abs(np.dot(d / size, way)) < .995:
                continue
            on = np.abs((points - points[j]) @ np.float32([d[1], -d[0]]) / size) < 1.
            if on.sum() > most:
                most, line = on.sum(), points[on]
        if isinstance(line, tuple) or most < 20:
            lines.append((a, way))
        else:
            vx, vy, x, y = cv2.fitLine(line, cv2.DIST_HUBER, 0, .01, .01).ravel()
            lines.append((np.float32([x, y]), np.float32([vx, vy])))
    corners = []
    for i in range(4):  # where a side meets the one before it
        (p, u), (r, v) = lines[i - 1], lines[i]
        cross = u[0] * v[1] - u[1] * v[0]
        if abs(cross) < .2:
            return q
        corners.append(p + u * ((r[0] - p[0]) * v[1] - (r[1] - p[1]) * v[0]) / cross)
    return np.float32(corners)


def upright(card: np.ndarray) -> bool:
    """Whether a cut-out card is the right way up: if its detail is more like that of the cards of some era that way than turned around. It was right on
    all of 167 other cards, also blurred and badly cut."""
    global _eras
    w, h = 42, 59
    if _eras is None:
        a = cv2.imdecode(np.frombuffer(WAY_UP.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32) - 128
        _eras = [np.stack([a[y:y + h, :w], a[y:y + h, w:]]) for y in range(0, len(a), h)]
        _eras = [e / np.linalg.norm(e) for e in _eras]
    lab = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(card, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1)
    detail = []
    for way in ((0, 1), (1, 0)):
        a = cv2.resize(np.log(np.abs(cv2.Sobel(lab, cv2.CV_32F, *way)).sum(2) + 20), (w, h), interpolation=cv2.INTER_AREA)
        a -= cv2.GaussianBlur(a, (0, 0), 7)
        detail.append(np.clip(a / (a.std() + 1e-6), -2.5, 2.5))
    detail = np.stack(detail)
    alike = [float(((detail - detail[:, ::-1, ::-1]) * e).sum()) for e in _eras]
    return max(alike) >= -min(alike)


def card_in(photo: np.ndarray) -> np.ndarray | None:
    """photo: RGB. → the card, 63 by 88 in shape and the right way up, or None if there isn't one to be seen whole."""
    card = _card_in(photo)
    return card if card is None or upright(card) else np.ascontiguousarray(card[::-1, ::-1])


def _card_in(photo: np.ndarray) -> np.ndarray | None:
    s = min(1, LONGEST / max(photo.shape[:2]))
    small = cv2.resize(photo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    outlines = _outlines(small)
    if .66 < w / h < .77:  # it may be cropped already
        outlines.append(np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    tries = []
    for q in outlines:
        for wide in (q, _widened(q)):
            if wide.min() < -.03 * max(w, h) or wide[:, 0].max() > w + .03 * max(w, h) or wide[:, 1].max() > h + .03 * max(w, h):
                continue
            a, b, c, d = _sides(wide)
            for turn in ((0, 2) if a + c < b + d else (1, 3)):
                up = np.roll(wide, -turn, 0)
                tries.append((_framed(_cut(small, up, .5)), up))
    if not tries:
        return None
    best = None
    for _, q in sorted(tries, key=lambda t: -t[0])[:4]:
        at = _followed(small, q, .02 * max(w, h) + 4)
        for one in (q, at):
            score = _framed(_cut(small, one, .5)) + (.3 if one is at else 0)
            if best is None or score > best[0]:
                best = (score, one)
    score, q = best
    if score < 11:
        return None
    whole = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    if abs(w / h / (W / H) - 1) < .015 and (np.abs(q - whole).max() < CROPPED * h or _framed(_cut(small, whole, .5)) >= score):
        return photo  # (following its edge could only bend it)
    # once more, closely, at the photo's own size
    big = min(1, 2400 / max(photo.shape[:2]))
    fine = cv2.resize(photo, None, fx=big, fy=big, interpolation=cv2.INTER_AREA) if big < 1 else photo
    at = _followed(fine, q * big / s, 5 * big / s)
    if _framed(_cut(fine, at, .5)) < score - 1:
        at = q * big / s
    return _cut(fine, at)
