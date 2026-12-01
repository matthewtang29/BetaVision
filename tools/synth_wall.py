"""
synth_wall.py - draw fake climbing walls whose answers are known (ground truth).

A generated wall has a textured plywood background with panel seams and bolt holes,
uneven lighting, coloured / white / black / grey holds (shaded, some chalked, with a
bolt in the middle), and 3 to 4 grey multi-face volumes with a few holds bolted onto them.
Because the program places everything, it knows exactly where every hold and volume is,
so the picker's output can be scored without anyone annotating by hand.

    wall, truth = make_wall(seed)                 # one 1080 x 1920 wall (portrait phone frame)
    make_pan_video(seed, "pan.mp4")               # handheld pan over a tall wall + true homographies

Holds never touch each other (two touching holds of one colour are a known limitation,
not what this measures). Everything is deterministic for a given seed.

Run it on its own to save a few example walls:
    python tools/synth_wall.py --out eval_out/synthetic/examples --n 4
"""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

# BGR base colours. ROUTE_COLOURS are the ones the README's coloured-hold numbers are about.
COLOURS = {
    "red": (45, 40, 200), "blue": (190, 95, 30), "green": (60, 165, 55),
    "yellow": (40, 205, 235), "orange": (30, 125, 240), "pink": (175, 115, 235),
    "purple": (150, 60, 115), "white": (238, 238, 235), "black": (38, 36, 36), "grey": (120, 120, 118),
}
ROUTE_COLOURS = ("red", "blue", "green")
NEUTRAL = ("white", "black", "grey")


# ---------------------------------------------------------------- shapes
def _blob(rng, cx, cy, r, aspect, angle, n=48):
    """A hold outline: an ellipse with smooth random bumps (a few low harmonics)."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = np.ones(n)
    for k in (2, 3, 4):
        rad += rng.uniform(0, 0.12 / k * 2) * np.cos(k * t + rng.uniform(0, 2 * np.pi))
    x, y = r * rad * np.cos(t), r * aspect * rad * np.sin(t)
    c, s = math.cos(angle), math.sin(angle)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], 1).round().astype(np.int32)


def _volume(rng, cx, cy, R):
    """A volume: a convex outline of 4 to 6 corners and an apex inside it; each face is the
    triangle apex -> corner i -> corner i+1."""
    nv = int(rng.integers(4, 7))
    angs = np.sort(rng.uniform(0, 2 * np.pi, nv))
    while np.diff(np.r_[angs, angs[0] + 2 * np.pi]).min() < 0.6:      # keep corners spread out
        angs = np.sort(rng.uniform(0, 2 * np.pi, nv))
    rads = R * rng.uniform(0.75, 1.15, nv)
    outer = np.stack([cx + rads * np.cos(angs), cy + rads * np.sin(angs)], 1)
    hull = cv2.convexHull(outer.astype(np.float32)).reshape(-1, 2)
    apex = np.array([cx, cy]) + rng.uniform(-0.25, 0.25, 2) * R
    faces = [np.array([apex, hull[i], hull[(i + 1) % len(hull)]]).round().astype(np.int32)
             for i in range(len(hull))]
    return hull.round().astype(np.int32), faces


def _poly_mask(shape, pts):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(pts, np.int32)], 1)
    return m


# ---------------------------------------------------------------- drawing
def _background(rng, h, w):
    base = np.array(rng.choice([(196, 204, 210), (186, 196, 205), (205, 208, 206), (180, 188, 192)]), np.float32)
    img = np.empty((h, w, 3), np.float32)
    img[:] = base
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2.5)
    img += (grain / (grain.std() + 1e-6) * 4)[..., None]                       # paint / plywood texture
    img += rng.normal(0, 3, (h, w, 1))
    # panel seams (thin dark lines) every ~1.2 m, at a random offset
    step = int(w * rng.uniform(0.45, 0.6))
    for x in range(int(rng.integers(step // 3, step)), w, step):
        cv2.line(img, (x, 0), (x, h), (base * 0.72).tolist(), 2, cv2.LINE_AA)
    for y in range(int(rng.integers(step // 3, step)), h, step):
        cv2.line(img, (0, y), (w, y), (base * 0.72).tolist(), 2, cv2.LINE_AA)
    # bolt holes (T-nuts) on a jittered grid
    g = max(40, w // 14)
    for y in range(g // 2, h, g):
        for x in range(g // 2, w, g):
            if rng.random() < 0.8:
                p = (int(x + rng.normal(0, g * 0.08)), int(y + rng.normal(0, g * 0.08)))
                cv2.circle(img, p, max(3, w // 300), (60, 60, 62), -1, cv2.LINE_AA)
    return img


def _draw_volume(img, rng, faces, grey):
    """Each face is shaded by how it faces a light from the upper left, so faces differ."""
    light = np.array([-0.45, -0.6, 0.66])
    light /= np.linalg.norm(light)
    for f in faces:
        apex, a, b = f.astype(np.float32)
        # a face's normal: tilt it out of the wall towards its outer edge
        mid = (a + b) / 2 - apex
        n = np.array([mid[0], mid[1], np.linalg.norm(mid) * rng.uniform(0.9, 1.6)])
        n /= np.linalg.norm(n)
        shade = 0.6 + 0.55 * max(0.0, float(n @ light))
        col = np.clip(np.array(grey, np.float32) * shade + rng.normal(0, 2, 3), 0, 255)
        cv2.fillPoly(img, [f], col.tolist(), cv2.LINE_AA)
    for f in faces:                                           # thin darker edges between faces
        cv2.polylines(img, [f], True, (np.array(grey) * 0.55).tolist(), 2, cv2.LINE_AA)
    # a little texture so a face isn't perfectly flat
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.vstack(faces)], 1)
    for f in faces:
        cv2.fillPoly(m, [f], 1)
    tex = cv2.GaussianBlur(rng.normal(0, 1, img.shape[:2]).astype(np.float32), (0, 0), 2) * 3
    img += (tex * m)[..., None]


def _draw_hold(img, rng, pts, colour, chalk):
    h, w = img.shape[:2]
    x, y, bw, bh = cv2.boundingRect(pts)
    pad = max(bw, bh)
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
    sub = img[y0:y1, x0:x1]
    local = pts - [x0, y0]
    m = _poly_mask(sub.shape, local).astype(np.float32)
    # drop shadow: down and to the right of the hold
    off = max(2, int(0.18 * max(bw, bh)))
    sh = np.zeros_like(m)
    cv2.fillPoly(sh, [local + [off // 2, off]], 1.0)
    sh = cv2.GaussianBlur(sh, (0, 0), off * 0.6) * (1 - m)
    sub *= (1 - 0.35 * sh)[..., None]
    # body: base colour shaded from light (upper left) to dark (lower right), plus a highlight
    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]].astype(np.float32)
    cx, cy = local[:, 0].mean(), local[:, 1].mean()
    r = max(bw, bh) / 2
    d = ((xx - cx) * 0.6 + (yy - cy) * 0.8) / max(r, 1)
    shade = np.clip(1.08 - 0.28 * d, 0.65, 1.2)
    base = np.array(colour, np.float32) * rng.uniform(0.9, 1.08)
    body = base[None, None, :] * shade[..., None]
    hl = np.exp(-(((xx - cx + 0.35 * r) ** 2 + (yy - cy + 0.4 * r) ** 2) / (2 * (0.22 * r) ** 2)))
    body += (hl * rng.uniform(25, 60))[..., None]                                   # glossy spot
    body += cv2.GaussianBlur(rng.normal(0, 1, m.shape).astype(np.float32), (0, 0), 1.2)[..., None] * 5
    if chalk:                                                                        # white chalk smudge
        ch = np.zeros_like(m)
        c2 = (int(cx + rng.uniform(-0.4, 0.4) * r), int(cy + rng.uniform(-0.6, 0.0) * r))
        cv2.ellipse(ch, c2, (int(r * rng.uniform(0.3, 0.6)), int(r * rng.uniform(0.2, 0.4))),
                    rng.uniform(0, 180), 0, 360, 1.0, -1)
        ch = cv2.GaussianBlur(ch, (0, 0), max(1.0, r * 0.12)) * rng.uniform(0.35, 0.7)
        body = body * (1 - ch[..., None]) + 235 * ch[..., None]
    a = cv2.GaussianBlur(m, (3, 3), 0)[..., None]                                     # soft edge
    sub[:] = sub * (1 - a) + body * a
    # the bolt in the middle
    cv2.circle(sub, (int(cx), int(cy)), max(2, int(r * 0.12)), (55, 55, 55), -1, cv2.LINE_AA)


def _lighting(rng, h, w):
    """Uneven gym lighting: a gradient plus a few soft spotlights, about 0.6x to 1.15x."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = rng.uniform(-1, 1, 2)
    field = 0.9 + 0.12 * (g[0] * (xx / w - 0.5) + g[1] * (yy / h - 0.5))
    for _ in range(int(rng.integers(2, 4))):
        px, py, s = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.25, 0.5) * max(h, w)
        field += rng.uniform(0.08, 0.2) * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * s * s))
    field -= 0.15 * np.exp(-((xx - rng.uniform(0, w)) ** 2 + (yy - rng.uniform(0, h)) ** 2)
                           / (2 * (0.3 * max(h, w)) ** 2))                       # one darker corner
    return np.clip(field, 0.55, 1.2)


# ---------------------------------------------------------------- the wall
def make_wall(seed, size=(1080, 1920), n_holds=None, n_volumes=None):
    """Returns (BGR uint8 image, truth). truth = {"holds": [...], "volumes": [...], "size": [w, h]}.
    Each hold: {"id", "colour", "contour", "center", "volume" (index or None)}.
    Each volume: {"id", "contour" (convex outline), "faces"}. All in image pixels."""
    rng = np.random.default_rng(seed)
    w, h = size
    s = min(w, h) / 1080                                     # everything scales with the frame
    img = _background(rng, h, w)

    # volumes first (holds go around and on them)
    vols, taken = [], np.zeros((h, w), np.uint8)
    n_vol = n_volumes if n_volumes is not None else int(rng.integers(3, 5))
    tries = 0
    while len(vols) < n_vol and tries < 500:
        tries += 1
        R = rng.uniform(110, 170) * s
        cx, cy = rng.uniform(R * 1.3, w - R * 1.3), rng.uniform(R * 1.3, h - R * 1.3)
        hull, faces = _volume(rng, cx, cy, R)
        m = cv2.dilate(_poly_mask(img.shape, hull), np.ones((int(40 * s), int(40 * s)), np.uint8))
        if (m & taken).any():
            continue
        taken |= m
        grey = np.array([1, 1, 1]) * rng.uniform(150, 195) + rng.normal(0, 2, 3)
        _draw_volume(img, rng, faces, grey)
        vols.append({"id": f"V{len(vols) + 1}", "contour": hull.tolist(), "faces": [f.tolist() for f in faces]})

    # holds: route colours get several each, the rest are a mix of everything
    holds = []
    occupied = np.zeros((h, w), np.uint8)
    vol_masks = [_poly_mask(img.shape, v["contour"]) for v in vols]
    inner = [cv2.erode(vm, np.ones((int(30 * s),) * 2, np.uint8)) for vm in vol_masks]
    n_total = n_holds if n_holds is not None else int(rng.integers(55, 75))
    plan = []
    for c in ROUTE_COLOURS:
        plan += [c] * int(rng.integers(6, 10))
    others = [c for c in COLOURS if c not in ROUTE_COLOURS]
    plan += list(rng.choice(others, max(0, n_total - len(plan))))
    # 1 to 3 holds per volume: always one off-route colour, sometimes a route colour
    on_vol = []
    for vi in range(len(vols)):
        k = int(rng.integers(1, 4))
        cols = [str(rng.choice(others[:4]))] + [str(rng.choice(list(ROUTE_COLOURS) + others[:4])) for _ in range(k - 1)]
        on_vol += [(vi, c) for c in cols]
    jobs = [(vi, c) for vi, c in on_vol] + [(None, c) for c in plan]

    for vi, colour in jobs:
        for _ in range(300):
            r = rng.uniform(17, 40) * s
            if vi is None:
                cx, cy = rng.uniform(r * 2, w - r * 2), rng.uniform(r * 2, h - r * 2)
            else:
                ys, xs = np.nonzero(inner[vi])
                if not len(xs):
                    break
                j = int(rng.integers(len(xs)))
                cx, cy, r = float(xs[j]), float(ys[j]), r * 0.8
            pts = _blob(rng, cx, cy, r, rng.uniform(0.55, 1.0), rng.uniform(0, np.pi))
            m = _poly_mask(img.shape, pts)
            gap = cv2.dilate(m, np.ones((int(26 * s),) * 2, np.uint8))         # never touch another hold
            if (gap & occupied).any():
                continue
            if vi is None and any((cv2.dilate(m, np.ones((int(14 * s),) * 2, np.uint8)) & vm).any()
                                  for vm in vol_masks):
                continue                                                         # wall holds stay off volumes
            occupied |= m
            _draw_hold(img, rng, pts, COLOURS[colour], chalk=rng.random() < 0.4)
            mo = cv2.moments(pts)
            holds.append({"id": len(holds) + 1, "colour": colour, "contour": pts.tolist(),
                          "center": [int(mo["m10"] / mo["m00"]), int(mo["m01"] / mo["m00"])], "volume": vi})
            break

    img *= _lighting(rng, h, w)[..., None]
    img += rng.normal(0, 2.5, img.shape)                                         # sensor noise
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.6)
    return img, {"holds": holds, "volumes": vols, "size": [w, h], "seed": seed}


# ---------------------------------------------------------------- a handheld pan
def make_pan_video(seed, path, frame=(720, 1280), n_frames=150, fps=30):
    """A handheld phone panning up a tall wall: drift, shake, a little zoom and roll, a slight
    tilt, and motion blur. Returns (truth, wall image, true homographies), where homography k
    maps WALL pixels to frame k's pixels (so frame 0 -> frame k is H[k] @ inv(H[0]))."""
    rng = np.random.default_rng(10_000 + seed)
    fw, fh = frame
    ww, wh = int(fw * 1.6), int(fh * 2.2)
    wall, truth = make_wall(seed, (ww, wh), n_holds=int(rng.integers(90, 120)), n_volumes=4)
    t = np.linspace(0, 1, n_frames)
    def smooth(k):
        """Smooth random wobble over time, scaled to standard deviation 1 (handheld shake)."""
        v = cv2.GaussianBlur(rng.normal(0, 1, (n_frames, 1)).astype(np.float32), (1, 0), k).ravel()
        return v / max(1e-6, float(v.std()))

    cx = ww / 2 + fw * 0.18 * np.sin(2 * np.pi * t * rng.uniform(0.6, 1.2)) + 6 * smooth(3)
    cy = wh - fh * 0.62 - t * (wh - fh * 1.25) + 6 * smooth(3)                    # bottom to top
    zoom = 1.0 + 0.12 * np.sin(np.pi * t) * rng.choice([-1, 1]) + 0.01 * smooth(6)
    roll = np.radians(3.0 * np.sin(2 * np.pi * t * 0.7) + 0.4 * smooth(4))
    tilt = 1.5e-5 * np.sin(np.pi * t)                                              # slight perspective
    Hs, writer = [], cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (fw, fh))
    prev_c = None
    for k in range(n_frames):
        c, s_ = math.cos(roll[k]), math.sin(roll[k])
        A = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ np.diag([zoom[k], zoom[k], 1])
        Hm = np.array([[1, 0, fw / 2], [0, 1, fh / 2], [0, 0, 1]]) @ A @ \
            np.array([[1, 0, -cx[k]], [0, 1, -cy[k]], [0, 0, 1]])
        Hm = np.array([[1, 0, 0], [0, 1, 0], [0, tilt[k], 1]]) @ Hm
        Hs.append(Hm / Hm[2, 2])
        f = cv2.warpPerspective(wall, Hs[-1], (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        cur = np.array([cx[k], cy[k]])
        if prev_c is not None:                                                     # motion blur along the move
            d = (cur - prev_c) * zoom[k]
            n = int(min(25, np.hypot(*d)))
            if n >= 2:
                ker = np.zeros((n, n), np.float32)
                cv2.line(ker, (0, 0), (n - 1, int(round((n - 1) * abs(d[1]) / max(np.hypot(*d), 1e-6)))), 1.0)
                f = cv2.filter2D(f, -1, ker / ker.sum())
        prev_c = cur
        writer.write(f)
    writer.release()
    return truth, wall, Hs


# ---------------------------------------------------------------- examples
def draw_truth(img, truth):
    """The wall with every true hold outlined in its colour name and volumes in white."""
    out = img.copy()
    for v in truth["volumes"]:
        cv2.polylines(out, [np.array(v["contour"], np.int32)], True, (255, 255, 255), 3, cv2.LINE_AA)
    for hd in truth["holds"]:
        cv2.polylines(out, [np.array(hd["contour"], np.int32)], True, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, hd["colour"][:3], tuple(hd["center"]), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "eval_out" / "synthetic" / "examples"))
    ap.add_argument("--n", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(args.n):
        img, truth = make_wall(seed)
        cv2.imwrite(str(out / f"wall_{seed:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(out / f"wall_{seed:02d}_truth.jpg"), draw_truth(img, truth), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"wall {seed}: {len(truth['holds'])} holds, {len(truth['volumes'])} volumes")
    print(f"saved in {out}")


if __name__ == "__main__":
    main()
