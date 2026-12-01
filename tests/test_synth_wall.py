"""The synthetic wall generator behind tools/eval_synthetic.py: its answers must be right,
or the accuracy numbers in the README mean nothing."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import synth_wall as sw  # noqa: E402

SIZE = (540, 960)          # half size: the same drawing, faster


def _mask(shape, cnt):
    return sw._poly_mask(shape, cnt)


def test_same_seed_same_wall():
    a, ta = sw.make_wall(3, SIZE)
    b, tb = sw.make_wall(3, SIZE)
    assert np.array_equal(a, b) and ta == tb
    c, _ = sw.make_wall(4, SIZE)
    assert not np.array_equal(a, c)


def test_truth_is_inside_the_picture_and_complete():
    img, t = sw.make_wall(1, SIZE)
    h, w = img.shape[:2]
    assert t["size"] == [w, h]
    assert 3 <= len(t["volumes"]) <= 4
    assert len(t["holds"]) >= 40
    for c in sw.ROUTE_COLOURS:
        assert sum(hd["colour"] == c for hd in t["holds"]) >= 6
    for hd in t["holds"]:
        pts = np.array(hd["contour"])
        assert pts[:, 0].min() >= 0 and pts[:, 1].min() >= 0 and pts[:, 0].max() < w and pts[:, 1].max() < h
        assert cv2.pointPolygonTest(pts.astype(np.int32), tuple(map(float, hd["center"])), False) >= 0


def test_holds_never_touch():
    img, t = sw.make_wall(2, SIZE)
    total = np.zeros(img.shape[:2], np.int32)
    for hd in t["holds"]:
        total += cv2.dilate(_mask(img.shape, hd["contour"]), np.ones((5, 5), np.uint8))
    assert total.max() == 1


def test_volume_holds_sit_on_their_volume_and_wall_holds_do_not():
    img, t = sw.make_wall(5, SIZE)
    vm = [_mask(img.shape, v["contour"]) for v in t["volumes"]]
    on = [hd for hd in t["holds"] if hd["volume"] is not None]
    assert on, "every volume gets at least one hold"
    for hd in t["holds"]:
        m = _mask(img.shape, hd["contour"])
        if hd["volume"] is None:
            assert not any((m & v).any() for v in vm)
        else:
            assert (m & vm[hd["volume"]]).sum() == m.sum()


def test_holds_are_drawn_in_their_colour():
    img, t = sw.make_wall(6, SIZE)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    for hd in t["holds"]:
        if hd["colour"] not in ("red", "blue", "green"):
            continue
        m = cv2.erode(_mask(img.shape, hd["contour"]), np.ones((5, 5), np.uint8)) > 0
        a, b = np.median(lab[..., 1][m]) - 128, np.median(lab[..., 2][m]) - 128
        hue = np.degrees(np.arctan2(b, a))
        assert np.hypot(a, b) > 20, hd
        expected = {"red": (0, 60), "green": (120, 180), "blue": (-120, -60)}[hd["colour"]]
        assert expected[0] <= hue <= expected[1], (hd["colour"], hue)


def test_pan_video_matches_its_homographies(tmp_path):
    path = tmp_path / "pan.mp4"
    truth, wall, Hs = sw.make_pan_video(0, path, frame=(360, 640), n_frames=12)
    cap = cv2.VideoCapture(str(path))
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if n == 6:      # the frame is the wall seen through that frame's homography
            ref = cv2.warpPerspective(wall, Hs[6], (360, 640))
            assert np.abs(cv2.GaussianBlur(f, (9, 9), 0).astype(int)
                          - cv2.GaussianBlur(ref, (9, 9), 0).astype(int)).mean() < 12
        n += 1
    assert n == len(Hs) == 12
