"""Where exactly the artwork is on a card, to show nothing but that: inside its frame, without the evolution badge in its corner. (Only for showing it. The foil is
looked up in the fixed areas in __main__.py.)"""
import cv2
import numpy as np

SIZE = (600, 825)  # width, height that a card is looked at in
# The corners of the artwork on most cards, on Trainers, on Rocket's Mewtwo (it's shorter), on the EX sets' cards (Ruby & Sapphire to Power Keepers)
# and on their Trainers, on the Diamond & Pearl to Arceus cards, and on e-Cards
LAYOUTS = {
    "card": [(64, 94), (538, 94), (538, 423), (64, 423)],
    "trainer": [(55, 187), (555, 187), (555, 462), (55, 462)],
    "short": [(64, 98), (533, 98), (533, 357), (64, 357)],
    "ex": [(44, 77), (556, 77), (556, 385), (44, 385)],
    "ex trainer": [(57, 117), (547, 117), (547, 400), (57, 400)],
    "dp": [(44, 77), (556, 77), (556, 410), (44, 410)],
    "e-card": [(59, 174), (63, 159), (71, 144), (90, 124), (115, 114), (134, 101), (146, 98), (485, 98), (490, 100), (581, 100), (581, 402), (212, 402), (144, 399),
               (119, 393), (92, 378), (81, 367), (71, 353), (62, 330), (59, 302)],
}
BEVEL = range(9, 15)  # how wide the frame's bevel can be: the artwork begins at its inner edge
# The evolution badge from the artwork's top left corner: the ragged one, and the middle and reach of the Neo sets' round one
BADGE, ROUND_BADGE = [(-9, -9), (80, -9), (80, 0), (66, 8), (60, 16), (54, 24), (43, 32), (39, 37), (33, 44), (-9, 45)], ((-7, -18), 53)
EX_BADGE = (16, 18, 20), (42, 44, 46)  # that of the EX sets is round too, at the bottom left corner: how far out its middle can be, and its reach
SHARP = 8.  # an edge that's sharper than this counts as this
NO_FRAME = 3.  # if the edges found are less sharp than this on average, it isn't the frame
UNLIKELY = .5  # an e-Card's frame must fit this much better than the others: some of it lies along the EX sets'
ENDS = range(376, 398), .85  # where the EX sets' artwork ends there's a line this much of its width or more. On the Diamond & Pearl to Arceus cards it goes on, some 25 lower
COVERED = .88  # how sharp the frame's corner is beside the rest of it, if it isn't under a badge


def _round(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def _edges(card: np.ndarray) -> np.ndarray:
    """How sharp the edges are, without those of the sparkles, which are small and bright."""
    plain = cv2.medianBlur(cv2.morphologyEx(card, cv2.MORPH_OPEN, _round(7)), 7)
    lab = cv2.GaussianBlur(cv2.cvtColor(plain.astype(np.float32) / 255, cv2.COLOR_RGB2LAB), (0, 0), 1.)
    return np.minimum(np.sqrt(sum(cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1) ** 2 for c in range(3))) / 8, SHARP)


def _moved(corners, sides) -> np.ndarray:
    """A layout's artwork, with its left, top, right and bottom moved by this much."""
    corners = np.float32(corners)
    (l, t), (r, b) = corners.min(0), corners.max(0)
    to = np.float32([l + sides[0], t + sides[1], r + sides[2], b + sides[3]])
    at = (corners - (l, t)) / (r - l, b - t) * (to[2:] - to[:2]) + to[:2]
    return cv2.fillPoly(np.zeros(SIZE[::-1], np.uint8), [np.round(at * 16).astype(np.int32)], 1, shift=4)


def _on(edges, place) -> float:
    return float(edges[cv2.morphologyEx(place, cv2.MORPH_GRADIENT, _round(3)) > 0].mean())


def _behind_the_bevel(edges, corners) -> list[int]:
    (l, t), (r, b) = np.int32(corners).min(0), np.int32(corners).max(0)
    down, across = edges[t + 55:b - 15].mean(0), edges[:, l + 90:l + (r - l) * 2 // 3].mean(1)  # (where neither the badge nor the stage's name is)
    sides = []
    for line, at, out in ((down, l, -1), (across, t, -1), (down, r, 1), (across, b, 1)):
        sides.append(max(range(-8, 7), key=lambda by: line[at + by] + max(line[at + by + out * wide] for wide in BEVEL) - abs(by) * .02))
    return sides


def _innermost(edges, corners, sides) -> list[int]:
    """The same sides, but none on the outer of the two lines that the EX sets' frame has. The inner one, where the artwork begins, is this near to it and
    is nearly as long as the side; a drawing's own lines aren't."""
    (l, t), (r, b) = np.int32(corners).min(0) + sides[:2], np.int32(corners).max(0) + sides[2:]
    down, across, moved = edges[t + 15:b - 60], edges[:, l + 90:r - 15], list(sides)
    for side, (lines, at, way) in enumerate(((down.T, l, 1), (across, t, 1), (down.T, r, -1), (across, b, -1))):
        near = lambda by: lines[at + way * by - 1:at + way * by + 2].max(0)
        long = {by: float((near(by) > SHARP / 3).mean()) for by in range(3, 15)}
        inner = [by for by in range(5, 15) if long[by] > .72 and min(long[k] for k in range(3, by)) < .72 * long[by]]
        if inner:
            end = next((by for by in range(inner[0], inner[0] + 7) if long.get(by + 1, 0) <= .72), inner[0] + 6)
            moved[side] += way * max(end - 2, inner[0])  # (a line is some 6 wide here, and the artwork begins past its middle)
    # where the inner line can't be made out: the frame is always as large, so a side is only further out if the one across from it is further in
    out = [-moved[0], -moved[1], moved[2], moved[3]]
    most = [max(0, -out[side - 2]) for side in range(4)]
    out = [m if o > m + 1 else o for o, m in zip(out, most)]
    return [-out[0], -out[1], out[2], out[3]]


def _ends_early(edges) -> bool:
    rows, most = ENDS
    return max(float((edges[y - 1:y + 2, 150:540].max(0) > SHARP / 3).mean()) for y in rows) >= most


def _badge(edges, place, ex=False) -> np.ndarray | None:
    """Where the evolution badge covers the artwork, if there is one: then the frame's corner isn't to be seen, but the badge's own edge is. ex: it's a card of the EX sets."""
    ys, xs = np.nonzero(place)
    l, t, r, b = xs.min(), ys.min(), xs.max(), ys.max()
    near = cv2.dilate(edges, np.ones((3, 3)))
    inside = cv2.erode(place, _round(9)) > 0
    if ex:
        circle = lambda x, y, reach, thick: cv2.circle(np.zeros(place.shape, np.uint8), (int(l + x), int(b + y)), reach, 1, thick)
        rim, *at = max((float(near[(circle(x, y, reach, 1) > 0) & inside].mean()), x, y, reach) for x in EX_BADGE[0] for y in EX_BADGE[0] for reach in EX_BADGE[1])
        return circle(*at, -1) if rim > np.append(near[b, l + 2:l + 36], near[b - 16:b, l]).mean() else None
    corner = np.append(near[t, l + 2:l + 58], near[t + 2:t + 30, l]).mean()
    rest = np.append(near[t, l + 90:l + (r - l) * 2 // 3], near[t + 60:b - 15, l]).mean()
    if corner > COVERED * rest:
        return None
    ragged, rounded = np.zeros(place.shape, np.uint8), np.zeros(place.shape, np.uint8)
    cv2.fillPoly(ragged, [np.int32(BADGE) + (l, t)], 1)
    middle, reach = ROUND_BADGE
    cv2.circle(rounded, (int(l + middle[0]), int(t + middle[1])), reach, 1, -1)
    inside = cv2.erode(place, _round(5))
    along = lambda badge: near[(cv2.morphologyEx(badge, cv2.MORPH_GRADIENT, _round(3)) > 0) & (inside > 0)].mean()
    return max(ragged, rounded, key=along)


def artwork(card: np.ndarray) -> tuple[slice, slice, np.ndarray] | None:
    """card: a whole card → the rows and columns the artwork is in, and which spots of those are its. None if its frame can't be made out."""
    edges, best = _edges(cv2.resize(card, SIZE, interpolation=cv2.INTER_AREA)), None
    for name, corners in LAYOUTS.items():
        if name == "dp" and _ends_early(edges):
            continue
        sides = [0, 0, 0, 0]
        for _ in range(2):
            for side in range(4):
                sides[side] = max(range(-8, 9), key=lambda by: _on(edges, _moved(corners, [*sides[:side], by, *sides[side + 1:]])) - abs(by) * .03)
        fit = _on(edges, _moved(corners, sides))
        rank = fit - UNLIKELY * (name == "e-card")
        if best is None or rank > best[0]:
            best = rank, fit, name, sides
    _, fit, name, sides = best
    if fit < NO_FRAME:
        return None
    if name in ("ex", "ex trainer"):
        sides = _innermost(edges, LAYOUTS[name], sides)
    elif name in ("card", "short"):
        sides = _behind_the_bevel(edges, LAYOUTS[name])
    place = _moved(LAYOUTS[name], sides)
    badge = _badge(edges, place, name == "ex") if name in ("card", "ex") else None
    if badge is not None:
        place = place & (1 - badge)
    place = cv2.erode(place, _round(5 if name == "ex" else 3))  # (nothing of the frame's own edge)
    place = cv2.resize(place.astype(np.float32), card.shape[1::-1], interpolation=cv2.INTER_LINEAR) > .99
    ys, xs = np.nonzero(place)
    rows, columns = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    return rows, columns, place[rows, columns]
