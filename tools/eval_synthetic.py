"""
eval_synthetic.py - score hold, volume and off-route detection, and camera tracking, on
generated walls whose answers are known (tools/synth_wall.py).

For every wall (one seed each):
  holds      For each colour, click the centre of one hold of that colour (one not on a volume)
             the way the web app does, and compare what's found with the true holds of that colour.
             A true hold counts as found when a found outline contains its centre; a found outline
             that contains no true hold of the clicked colour is a false hold.
  volumes    detect_volumes() against the true volumes: matched by overlap (IoU >= 0.5).
  cut-outs   With the route set to each of red / blue / green: holds of other colours sitting on
             a volume should be cut out of it; route holds on a volume must not be.
  off-route  Coloured holds of other colours on the plain wall should be found as off-route.
Then, once per --pan video: a handheld pan over a tall wall with known camera motion,
run through track_camera(), and how far the outlines land from their holds in each frame.

    python tools/eval_synthetic.py                    # 16 walls + 2 pan videos, about 5 minutes
    python tools/eval_synthetic.py --walls 4 --pans 0 # quick check
    python tools/eval_synthetic.py --tag before       # outputs go to eval_out/synthetic/<tag>/

Writes one picture per wall (true outlines thin black, found outlines thick: green = right,
red = false, magenta cross = click), pan_<n>.mp4, and summary.json. Prints the table the
README's Accuracy section is taken from.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import climb_holds as ch          # noqa: E402
import climb_motion as cm         # noqa: E402
import climb_offroute as co       # noqa: E402
import climb_volumes as cvol      # noqa: E402
import synth_wall as sw           # noqa: E402

COLOUR_CLICKS = ("red", "blue", "green", "yellow", "orange", "pink", "purple", "white", "black", "grey")


def contains(cnt, pt):
    return cv2.pointPolygonTest(np.array(cnt, np.int32), (float(pt[0]), float(pt[1])), False) >= 0


def iou(a, b, shape):
    ma, mb = sw._poly_mask(shape, a), sw._poly_mask(shape, b)
    inter = int((ma & mb).sum())
    return inter / max(1, int((ma | mb).sum()))


def min_area_for(img, min_size=3):
    h, w = img.shape[:2]
    return int(ch._fd(h, w)[1] * min_size / 10000)


def pick(fc, x, y, min_area):
    """One AUTO click, as the web app does it."""
    m = ch.hold_model(fc, x, y)
    if m.get("reject"):
        return [], m
    return ch.combine(ch.find_holds_auto(fc, [m], 22, min_area), [], []), m


# ---------------------------------------------------------------- one wall
def score_wall(seed, out_dir):
    img, truth = sw.make_wall(seed)
    shape = img.shape
    fc = ch.FrameColour(img)
    min_area = min_area_for(img)
    holds_t = truth["holds"]
    res = {"seed": seed, "holds": {}, "volumes": {}, "cutouts": {}, "off_route": {}}
    pic = img.copy()
    for hd in holds_t:
        cv2.polylines(pic, [np.array(hd["contour"], np.int32)], True, (0, 0, 0), 1, cv2.LINE_AA)

    # ---- holds: one click per colour
    found_by_colour = {}
    for colour in COLOUR_CLICKS:
        same = [hd for hd in holds_t if hd["colour"] == colour]
        target = next((hd for hd in same if hd["volume"] is None), None)
        if target is None:
            continue
        x, y = target["center"]
        found, model = pick(fc, x, y, min_area)
        found_by_colour[colour] = (found, model)
        hit = [any(contains(f["contour"], t["center"]) for f in found) for t in same]
        false = [f for f in found if not any(contains(f["contour"], t["center"]) for t in same)]
        res["holds"][colour] = {"true": len(same), "found": int(sum(hit)), "false": len(false),
                                "clicked_in": any(contains(f["contour"], (x, y)) for f in found),
                                "on_volumes_true": sum(t["volume"] is not None for t in same),
                                "on_volumes_found": sum(h_ and t["volume"] is not None for h_, t in zip(hit, same)),
                                "reject": model.get("message", "") if model.get("reject") else ""}
        if colour in ("red",):                                           # draw one route on the picture
            for f in found:
                ok = f not in false
                cv2.polylines(pic, [np.array(f["contour"], np.int32)], True, (0, 200, 0) if ok else (0, 0, 255),
                              4, cv2.LINE_AA)
            cv2.drawMarker(pic, (x, y), (255, 0, 255), cv2.MARKER_CROSS, 40, 4)

    # ---- volumes
    vols_found = cvol.detect_volumes(img)
    vt = truth["volumes"]
    ious = [[iou(t["contour"], f["contour"], shape) for f in vols_found] for t in vt]
    matched_t, matched_f = set(), set()
    pairs = sorted(((ious[i][j], i, j) for i in range(len(vt)) for j in range(len(vols_found))), reverse=True)
    best = []
    for v, i, j in pairs:
        if v >= 0.5 and i not in matched_t and j not in matched_f:
            matched_t.add(i)
            matched_f.add(j)
            best.append(v)
    res["volumes"] = {"true": len(vt), "found": len(matched_t), "false": len(vols_found) - len(matched_f),
                      "iou": [round(v, 3) for v in best]}
    for k, f in enumerate(vols_found):
        cv2.polylines(pic, [np.array(f["contour"], np.int32)], True,
                      (255, 255, 255) if k in matched_f else (0, 0, 255), 3, cv2.LINE_AA)

    # ---- cut-outs and off-route holds, with each route colour in turn
    cands = co.detect(fc, min_area)
    for route in sw.ROUTE_COLOURS:
        if route not in found_by_colour:
            continue
        holds, model = found_by_colour[route]
        vols, _ = ch.filter_coloured_volumes(fc.lab, [dict(v) for v in vols_found], holds)
        vols = cvol.cut_foreign_holds(cvol.renumber(vols), img, ch.route_mask(holds, shape), min_area)
        cuts = [e for v in vols for e in v.get("exclude", [])]
        on_found_vol = lambda t: any(contains(v["contour"], t["center"]) for v in vols)   # noqa: E731
        foreign = [t for t in holds_t if t["volume"] is not None and t["colour"] != route and on_found_vol(t)]
        own = [t for t in holds_t if t["volume"] is not None and t["colour"] == route and on_found_vol(t)]
        res["cutouts"][route] = {
            "foreign": len(foreign), "foreign_cut": sum(any(contains(e, t["center"]) for e in cuts) for t in foreign),
            "route": len(own), "route_cut": sum(any(contains(e, t["center"]) for e in cuts) for t in own)}
        off = co.find_off_route(fc, holds, vols, [model], (), min_area, cands=cands)
        want = [t for t in holds_t if t["volume"] is None and t["colour"] != route and t["colour"] not in sw.NEUTRAL]
        neutral = [t for t in holds_t if t["volume"] is None and t["colour"] in sw.NEUTRAL]
        others = [t for t in holds_t if t["colour"] != route]
        res["off_route"][route] = {
            "true": len(want), "found": sum(any(contains(o["contour"], t["center"]) for o in off) for t in want),
            "false": sum(not any(contains(o["contour"], t["center"]) for t in others) for o in off),
            "route_flagged": sum(any(contains(o["contour"], t["center"]) for o in off)
                                 for t in holds_t if t["colour"] == route),
            "neutral_true": len(neutral)}

    cv2.imwrite(str(out_dir / f"wall_{seed:02d}.jpg"), cv2.resize(pic, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    return res


# ---------------------------------------------------------------- a handheld pan
def score_pan(seed, out_dir):
    path = out_dir / f"pan_{seed}.mp4"
    truth, wall, Hs = sw.make_pan_video(seed, path)
    fw, fh = 720, 1280
    ref = 0
    t0 = time.perf_counter()
    cam = cm.track_camera(path, ref)
    secs = time.perf_counter() - t0
    centres = np.array([hd["center"] for hd in truth["holds"]], np.float32)
    in_view = lambda p, m=0.0: ((p[:, 0] >= m * fw) & (p[:, 0] < (1 - m) * fw)      # noqa: E731
                                & (p[:, 1] >= m * fh) & (p[:, 1] < (1 - m) * fh))
    # Where each hold gets marked, as the app does it on a moving camera: on the keyframes it
    # picks to cover the wall, each hold on the keyframe that shows it nearest the middle (marked
    # perfectly there), converted to base-frame pixels through that keyframe's homography.
    keys = cm.pick_keyframes(cam, fw, fh)
    base = np.full((len(centres), 2), np.nan, np.float32)
    best = np.full(len(centres), np.inf)
    for f in keys:
        p = cm.warp_points(centres, Hs[f])
        d = np.hypot(p[:, 0] / fw - 0.5, p[:, 1] / fh - 0.5)
        take = in_view(p, 0.05) & (d < best)
        base[take] = cm.warp_points(p[take], np.linalg.inv(cam[f]))
        best[take] = d[take]
    # the same, if the whole route were marked on the reference frame alone (holds it shows)
    ref_pts = cm.warp_points(centres, Hs[ref])

    def drift(start):
        errs, none, per_frame = [], [], []
        for k in range(len(Hs)):
            true_k = cm.warp_points(centres, Hs[k])
            vis = in_view(true_k) & ~np.isnan(start[:, 0])
            if not vis.any():
                continue
            e = np.hypot(*(cm.warp_points(start[vis], cam[k]) - true_k[vis]).T)
            errs += e.tolist()
            none += np.hypot(*(ref_pts[vis] - true_k[vis]).T).tolist()    # no tracking: outlines never move
            per_frame.append(float(np.median(e)))
        return {"median_px": round(float(np.median(errs)), 2), "p95_px": round(float(np.percentile(errs, 95)), 2),
                "worst_frame_median_px": round(max(per_frame), 2), "no_tracking_median_px": round(float(np.median(none)), 1),
                "holds": int((~np.isnan(start[:, 0])).sum())}
    ref_only = np.where(in_view(ref_pts)[:, None], ref_pts, np.nan).astype(np.float32)
    return {"seed": seed, "frames": len(Hs), "track_s": round(secs, 1), "frame_size": [fw, fh],
            "keyframes": [int(k) for k in keys], "holds_total": len(centres),
            "keyframes_marked": drift(base), "reference_frame_marked": drift(ref_only)}


# ---------------------------------------------------------------- report
def report(walls, pans):
    lines = []
    tot = lambda key, cols, f: sum(w[key][c][f] for w in walls for c in cols if c in w[key])   # noqa: E731

    def holds_line(name, cols):
        t, f, fa = tot("holds", cols, "true"), tot("holds", cols, "found"), tot("holds", cols, "false")
        clicks = sum(1 for w in walls for c in cols if c in w["holds"])
        cin = sum(w["holds"][c]["clicked_in"] for w in walls for c in cols if c in w["holds"])
        return f"{name:34s} {f}/{t} found ({100 * f / max(t, 1):.0f}%), {fa} false, clicked hold in {cin}/{clicks}"
    lines.append(holds_line("Route colours (red/blue/green)", sw.ROUTE_COLOURS))
    vt = tot("holds", sw.ROUTE_COLOURS, "on_volumes_true")
    vf = tot("holds", sw.ROUTE_COLOURS, "on_volumes_found")
    lines.append(f"{'  of which on volumes':34s} {vf}/{vt}")
    lines.append(holds_line("Other colours", ("yellow", "orange", "pink", "purple")))
    for c in sw.NEUTRAL:
        lines.append(holds_line(f"{c.capitalize()} holds", (c,)))
    vt = sum(w["volumes"]["true"] for w in walls)
    vf = sum(w["volumes"]["found"] for w in walls)
    vfa = sum(w["volumes"]["false"] for w in walls)
    ious = [v for w in walls for v in w["volumes"]["iou"]]
    lines.append(f"{'Volumes':34s} {vf}/{vt} found, {vfa} false, outline overlap (IoU) median "
                 f"{np.median(ious) if ious else 0:.2f}")
    fc_, fcut = tot("cutouts", sw.ROUTE_COLOURS, "foreign"), tot("cutouts", sw.ROUTE_COLOURS, "foreign_cut")
    rc, rcut = tot("cutouts", sw.ROUTE_COLOURS, "route"), tot("cutouts", sw.ROUTE_COLOURS, "route_cut")
    lines.append(f"{'Off-route holds on volumes cut out':34s} {fcut}/{fc_}; route holds wrongly cut: {rcut}/{rc}")
    ot, of, ofa = (tot("off_route", sw.ROUTE_COLOURS, k) for k in ("true", "found", "false"))
    rf = tot("off_route", sw.ROUTE_COLOURS, "route_flagged")
    lines.append(f"{'Coloured off-route holds on wall':34s} {of}/{ot} found ({100 * of / max(ot, 1):.0f}%), "
                 f"{ofa} false, route holds marked off-route: {rf}")
    for p in pans:
        for key, label in (("keyframes_marked", "marked on keyframes"), ("reference_frame_marked", "marked on 1 frame")):
            d = p[key]
            lines.append(f"{'Pan ' + str(p['seed']) + ', ' + label:34s} median {d['median_px']} px, 95% within "
                         f"{d['p95_px']} px, worst frame {d['worst_frame_median_px']} px "
                         f"({d['holds']}/{p['holds_total']} holds); without tracking {d['no_tracking_median_px']} px")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--walls", type=int, default=16, help="number of walls (seeds 0..n-1)")
    ap.add_argument("--pans", type=int, default=2, help="number of handheld pan videos")
    ap.add_argument("--tag", default="latest")
    args = ap.parse_args()
    out_dir = ROOT / "eval_out" / "synthetic" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    walls, pans = [], []
    for seed in range(args.walls):
        t0 = time.perf_counter()
        walls.append(score_wall(seed, out_dir))
        h = walls[-1]["holds"]
        print(f"wall {seed:2d}  {time.perf_counter() - t0:5.1f}s  "
              + "  ".join(f"{c} {h[c]['found']}/{h[c]['true']}" + (f"+{h[c]['false']}" if h[c]['false'] else "")
                          for c in h)
              + f"  vols {walls[-1]['volumes']['found']}/{walls[-1]['volumes']['true']}"
              + (f"+{walls[-1]['volumes']['false']}" if walls[-1]['volumes']['false'] else ""), flush=True)
    for seed in range(args.pans):
        pans.append(score_pan(seed, out_dir))
        print(f"pan {seed}: {pans[-1]}", flush=True)
    text = report(walls, pans)
    (out_dir / "summary.json").write_text(json.dumps({"walls": walls, "pans": pans}, indent=1))
    (out_dir / "summary.txt").write_text(text + "\n")
    print("\n" + text)
    print(f"\npictures and summary in {out_dir}")


if __name__ == "__main__":
    main()
