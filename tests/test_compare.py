"""climb_compare: dynamic time warping, size-independent features, hold sequences and the
wall registration, on synthetic data."""

import cv2
import numpy as np
import pytest

import climb_compare as cc


# ---------------------------------------------------------------- DTW
def brute_dtw(C):
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    return D[n, m]


def test_dtw_matches_the_textbook_recurrence():
    rng = np.random.default_rng(0)
    for n, m in [(1, 1), (1, 5), (5, 1), (7, 9), (20, 13)]:
        C = rng.random((n, m))
        path, total = cc.dtw(C)
        assert total == pytest.approx(brute_dtw(C))
        assert path[0] == (0, 0) and path[-1] == (n - 1, m - 1)
        steps = np.diff(np.array(path), axis=0)
        assert ((steps >= 0) & (steps <= 1)).all() and (steps.sum(1) >= 1).all()
        assert sum(C[i, j] for i, j in path) == pytest.approx(total)


def test_dtw_identical_sequences_is_the_diagonal():
    x = np.sin(np.linspace(0, 6, 50))[:, None]
    path, total = cc.dtw(cc.cost_matrix(x, x))
    assert total == pytest.approx(0, abs=1e-9)
    assert path == [(i, i) for i in range(50)]


def test_dtw_recovers_a_known_time_warp():
    """B is A played at a varying speed (slow, then fast) and cut short at both ends; the
    alignment must find, for each A sample, the B sample that shows it."""
    t_a = np.linspace(0, 1, 300)
    curve = lambda t: np.stack([t, np.sin(7 * t), np.cos(13 * t) * t], 1)   # noqa: E731
    A = curve(t_a)
    # B's sample j shows A-time g(j): slow start, fast middle, a pause
    u = np.linspace(0, 1, 420)
    g = 0.1 + 0.8 * (u + 0.12 * np.sin(2 * np.pi * u))
    B = curve(g)
    lo, hi = np.searchsorted(t_a, g[0]), np.searchsorted(t_a, g[-1])
    path, _ = cc.dtw(cc.cost_matrix(A[lo:hi], B))
    jm = cc.path_map(path, hi - lo)
    truth = np.interp(t_a[lo:hi], g, np.arange(len(g)))
    err = np.abs(jm - truth)
    assert np.median(err) <= 1.0 and err.max() <= 4


def _cut_short(frac, seed=0, n_a=300, n_b=260):
    """A: a whole climb (a 3-D curve). B: the same climb at a different, varying speed that
    stops at A-time `frac` (a fall), with a little noise. Returns A, B, the A index B stops at."""
    rng = np.random.default_rng(seed)
    curve = lambda t: np.stack([t, np.sin(7 * t), np.cos(13 * t) * t], 1)   # noqa: E731
    t_a = np.linspace(0, 1, n_a)
    u = np.linspace(0, 1, n_b)
    g = frac * (u + 0.1 * np.sin(2 * np.pi * u))                           # B's A-time per sample
    return curve(t_a), curve(g) + rng.normal(0, 0.01, (n_b, 3)), int(round(frac * (n_a - 1)))


@pytest.mark.parametrize("frac", [0.35, 0.6, 0.85])
def test_open_end_dtw_finds_where_a_climb_stopped(frac):
    A, B, stop = _cut_short(frac)
    path, _ = cc.dtw(cc.cost_matrix(A, B), open_end="second")
    assert path[0] == (0, 0) and path[-1][1] == len(B) - 1
    assert abs(path[-1][0] - stop) <= 6                    # within 0.02 of the climb
    jm = cc.path_map(path, len(A))
    assert np.isnan(jm[path[-1][0] + 1:]).all() and np.isfinite(jm[:path[-1][0] + 1]).all()


def test_open_end_dtw_the_other_way_round():
    A, B, stop = _cut_short(0.5)
    path, _ = cc.dtw(cc.cost_matrix(B, A), open_end="first")
    assert path[-1][0] == len(B) - 1 and abs(path[-1][1] - stop) <= 6


def test_open_end_dtw_still_reaches_the_end_of_a_whole_climb():
    A, B, _ = _cut_short(1.0)
    path, _ = cc.dtw(cc.cost_matrix(A, B), open_end="second")
    assert path[-1][0] >= len(A) - 6


def test_closed_dtw_smears_a_fall_over_the_whole_climb():
    """Why open_end exists: forced to end together, the short climb's last frame is matched
    to the end of the whole one."""
    A, B, stop = _cut_short(0.5)
    path, _ = cc.dtw(cc.cost_matrix(A, B))
    assert path[-1] == (len(A) - 1, len(B) - 1)
    with pytest.raises(ValueError):
        cc.dtw(cc.cost_matrix(A, B), open_end="both")


def test_dtw_rejects_nan():
    with pytest.raises(ValueError):
        cc.dtw(np.array([[0.0, np.nan]]))


# ---------------------------------------------------------------- features
def skeleton(n=40, scale=1.0, shift=(0, 0), seed=0):
    """A climber reaching upward: (n, 16, 2) wall points + visibility. Joint layout follows
    climb_pose.JOINTS; scale and shift make a bigger/smaller climber elsewhere."""
    rng = np.random.default_rng(seed)
    base = {11: (-20, -60), 12: (20, -60), 13: (-40, -90), 14: (40, -30), 15: (-45, -120), 16: (50, 0),
            19: (-46, -130), 20: (52, 8), 23: (-15, 0), 24: (15, 0), 25: (-30, 40), 26: (30, 45),
            27: (-35, 85), 28: (35, 90), 29: (-40, 92), 30: (40, 97), 31: (-30, 95), 32: (30, 100)}
    pts = np.array([base[i] for i in cc.JOINT_IDS], float)
    wall = []
    for f in range(n):
        p = pts.copy()
        p[cc.J[15]] += (0, -f)                 # left hand creeps up
        p[cc.J[19]] += (0, -f)
        p[:, 1] -= 3 * f                       # whole body climbs
        wall.append(p * scale + (500, 800) + shift)
    wall = np.array(wall) + rng.normal(0, 0.01, (n, len(cc.JOINT_IDS), 2))
    return wall, np.ones((n, len(cc.JOINT_IDS)))


def test_posture_features_ignore_body_size_and_position():
    wa, va = skeleton()
    wb, vb = skeleton(scale=1.4, shift=(37, -20))
    box = (300, 300, 600)
    na, nb = cc.normalise(wa, va, box), cc.normalise(wb, vb, box)
    assert nb["torso"] == pytest.approx(1.4 * na["torso"], rel=1e-3)
    np.testing.assert_allclose(nb["limbs"], na["limbs"], atol=1e-3)   # torso lengths
    np.testing.assert_allclose(nb["angles"], na["angles"], atol=0.05)  # degrees
    # hip position is on the route, so it does move with where the climber is
    assert not np.allclose(nb["hip"], na["hip"], atol=1e-3)


def test_angles_measured_on_the_wall():
    a, b, c = np.array([[0, 0]]), np.array([[1, 0]]), np.array([[1, 1]])
    assert cc.angle_deg(a, b, c)[0] == pytest.approx(90)
    assert np.isnan(cc.angle_deg(b, b, c)[0])


def test_hip_position_is_relative_to_the_route():
    wall, vis = skeleton(n=5)
    hip = (wall[:, cc.J[23]] + wall[:, cc.J[24]]) / 2
    x0, y0, h = 100.0, 200.0, 400.0
    nf = cc.normalise(wall, vis, (x0, y0, h))
    np.testing.assert_allclose(nf["hip"][2], (hip[2] - (x0, y0)) / h, atol=0.02)


def test_missing_and_unsure_joints_are_filled_from_neighbours():
    wall, vis = skeleton(n=30)
    wall[10:14] = np.nan                       # pose lost for 4 frames
    vis[20, cc.J[19]] = 0.1                    # one unsure hand
    nf = cc.normalise(wall, vis, (0, 0, 500))
    assert np.isfinite(nf["hip"]).all() and np.isfinite(nf["limbs"]).all() and np.isfinite(nf["angles"]).all()
    F = cc.feature_matrix(nf)
    assert F.shape == (30, 2 + 8 + 6) and np.isfinite(F).all()


def test_route_box_from_holds_or_fallback():
    holds = [{"id": 1, "center": [100, 900]}, {"id": 2, "center": [300, 100]}]
    assert cc.route_box(holds) == (100.0, 100.0, 800.0)
    assert cc.route_box([], np.array([[0, 0], [50, 200], [np.nan, np.nan]])) == (0.0, 0.0, 200.0)


# ---------------------------------------------------------------- holds per limb, sequences
def test_runs_drop_short_contacts_and_merge_repeats():
    seq = [{"l_hand": h} for h in [1] * 6 + [2] * 2 + [1] * 5 + [""] * 3 + [3] * 4]
    assert cc.runs(seq, "l_hand", 3) == [(1, 0, 13), (3, 16, 20)]


def test_sequence_differences_in_words():
    d = cc.sequence_diffs([1, 2, 4, 5], [1, 3, 4, 5, "V1"])
    assert d == ["A used hold 2 where B used hold 3", "only B used volume V1"]
    assert cc.sequence_diffs([1, 2], [1, 2]) == []


def test_hold_cost_only_when_both_on_different_holds():
    FA, FB = np.zeros((2, 1)), np.zeros((2, 1))
    ca = cc.hold_codes([{"l_hand": 1}, {"l_hand": ""}], [1, 2])
    cb = cc.hold_codes([{"l_hand": 2}, {"l_hand": 1}], [1, 2])
    C = cc.alignment_cost(FA, FB, ca, cb)
    assert C[0, 0] == pytest.approx(cc.W_HOLD) and C[0, 1] == 0 and C[1, 0] == 0


def test_climb_window_starts_at_the_first_hand_on_a_hold():
    lh = [{"l_hand": "", "r_hand": ""}] * 60 + [{"l_hand": 1, "r_hand": ""}] * 30 + [{"l_hand": "", "r_hand": ""}] * 60
    s, e = cc.climb_window(lh, np.ones(150), fps=30)
    assert s == 60 - 9 and e == 90 + 9


# ---------------------------------------------------------------- registration
def texture(seed, h=960, w=540):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random((h // 4, w // 4)) * 255).astype(np.uint8), (3, 3), 0)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
    for _ in range(150):                                  # "holds": blobs with corners
        x, y, r = rng.integers(0, w), rng.integers(0, h), rng.integers(4, 14)
        cv2.circle(img, (int(x), int(y)), int(r), int(rng.integers(0, 255)), -1)
    return img


def test_registration_recovers_a_known_camera_change():
    wall = texture(1)
    G = np.array([[0.92, 0.06, 30], [-0.04, 0.95, 50], [2e-5, 1e-5, 1]])   # B's view of A's wall
    b_img = cv2.warpPerspective(wall, G, (wall.shape[1], wall.shape[0]))
    full = np.ones_like(wall) * 255
    # A's base = full-res pixels at 2x; samples are half-size with to_base = scale 2
    S = np.diag([2.0, 2, 1])
    a_samples = [(wall, S, full), (wall, S, full)]
    b_samples = [(b_img, S, full), (b_img, S, full)]
    R, stats = cc.register_samples(a_samples, b_samples, frame_w=1080)
    truth = S @ np.linalg.inv(G) @ np.linalg.inv(S)       # B base -> A base
    pts = np.array([[200, 300], [800, 1500], [500, 900]], float)
    np.testing.assert_allclose(cc.warp_pts(pts, R), cc.warp_pts(pts, truth), atol=3)
    assert stats["frame_pairs_agreeing"] == 4


def test_registration_refuses_different_walls():
    full = np.ones((960, 540), np.uint8) * 255
    S = np.diag([2.0, 2, 1])
    with pytest.raises(cc.RegistrationError):
        cc.register_samples([(texture(1), S, full)] * 2, [(texture(2), S, full)] * 2)


def test_summary_is_plain_json():
    import json
    out = cc.plain({"a": np.float64(1.5), "b": [np.bool_(True), np.int64(3)], "c": np.zeros(2)})
    assert json.loads(json.dumps(out)) == {"a": 1.5, "b": [True, 3], "c": [0.0, 0.0]}


# ---------------------------------------------------------------- a send against a fall, end to end
def _ladder_route():
    """Holds in four columns going up (left hand, right hand, left foot, right foot; the feet
    wide so no hand passes over a foot hold) plus an extra hold 99 up and right. Returns (holds, {(limb, level): hold id})."""
    holds, ids, hid = [], {}, 1
    cols = {"l_hand": (440, 700), "r_hand": (560, 640), "l_foot": (300, 980), "r_foot": (700, 940)}
    for level in range(5):
        for limb, (x, y) in cols.items():
            c = (x, y - 120 * level)
            holds.append({"id": hid, "center": c, "contour": [[c[0] - 15, c[1] - 15], [c[0] + 15, c[1] - 15],
                                                             [c[0] + 15, c[1] + 15], [c[0] - 15, c[1] + 15]]})
            ids[(limb, level)] = hid
            hid += 1
    holds.append({"id": 99, "center": (620, 400), "contour": [[605, 385], [635, 385], [635, 415], [605, 415]]})
    return holds, ids


def _body(limbs):
    """(16, 2) joints for a climber whose hands and feet are at `limbs` {limb: (x, y)}."""
    lh, rh, lf, rf = (np.array(limbs[k], float) for k in ("l_hand", "r_hand", "l_foot", "r_foot"))
    hip = (lh + rh + lf + rf) / 4 + (0, 40)
    p = {11: hip + (-20, -70), 12: hip + (20, -70), 23: hip + (-15, 0), 24: hip + (15, 0)}
    p[13], p[14] = (p[11] + lh) / 2 + (-25, 0), (p[12] + rh) / 2 + (25, 0)
    p[15], p[16], p[19], p[20] = lh, rh, lh, rh
    p[25], p[26] = (p[23] + lf) / 2 + (-30, 0), (p[24] + rf) / 2 + (30, 0)
    p[27], p[28], p[29], p[30], p[31], p[32] = lf, rf, lf + (-5, 3), rf + (5, 3), lf, rf
    return np.array([p[i] for i in cc.JOINT_IDS])


def _climb(holds, ids, n_moves, speed=1.0, swap=None, fall=False, fps=30):
    """A climb up the ladder: one limb moves per move (0.5 s moving, 0.5 s still, / speed).
    swap: (move index, hold id) puts that move's limb on another hold. fall: after n_moves the
    climber drops off and leaves the picture. Returns (wall (n, 16, 2), vis (n, 16))."""
    centre = {h["id"]: np.array(h["center"], float) for h in holds}
    order = ["l_hand", "r_hand", "l_foot", "r_foot"]
    state = {limb: centre[ids[(limb, 0)]] for limb in order}
    move_f, still_f = int(0.5 * fps / speed), int(0.5 * fps / speed)
    frames = [_body(state)] * int(fps)                     # a second on the start holds
    for k in range(n_moves):
        limb = order[k % 4]
        target = centre[swap[1]] if swap and swap[0] == k else centre[ids[(limb, k // 4 + 1)]]
        start = state[limb]
        for f in range(1, move_f + 1):
            frames.append(_body({**state, limb: start + (target - start) * f / move_f}))
        state = {**state, limb: target}
        frames += [_body(state)] * still_f
    vis = np.ones((len(frames), len(cc.JOINT_IDS)))
    if fall:
        for f in range(1, 11):                             # 1/3 s dropping, hands off everything
            frames.append(_body({k: v + (0, 40 * f) for k, v in state.items()}) + (0, 0))
        vis = np.vstack([vis, np.ones((10, len(cc.JOINT_IDS))), np.zeros((30, len(cc.JOINT_IDS)))])
        frames += [frames[-1]] * 30
    else:
        frames += [_body(state)] * int(fps)
        vis = np.vstack([vis, np.ones((int(fps), len(cc.JOINT_IDS)))])
    return np.array(frames), vis


def _fake_compare(monkeypatch, tmp_path, climbs, fell):
    """Run cc.compare on synthetic climbs {"a.mp4": (wall, vis), "b.mp4": ...}, with the
    camera, pose and wall registration (tested above) replaced by the identity."""
    def prepare(video, model, out_dir, base=None, data=None, cam=None, log=print, progress=None):
        wall, vis = climbs[Path(video).name]
        return {"video": Path(video), "name": Path(video).stem, "fps": 30.0, "base": 0,
                "cam": [np.eye(3)] * len(wall), "px": wall, "vis": vis, "wall": wall, "size": (1080, 1920)}
    monkeypatch.setattr(cc, "prepare", prepare)
    monkeypatch.setattr(cc, "sample_frames", lambda *a, **k: None)
    monkeypatch.setattr(cc, "register_samples", lambda *a, **k: (np.eye(3), {
        "inliers": 500, "frame_pairs_agreeing": 8, "median_error_px": 1.0}))
    monkeypatch.setattr(cc, "registration_image", lambda *a, **k: None)
    holds, _ = _ladder_route()
    return cc.compare("a.mp4", "b.mp4", {"frame": 0, "holds": holds}, tmp_path, render_video=False,
                      log=lambda m: None, fell=fell)


from pathlib import Path  # noqa: E402


@pytest.mark.parametrize("noise_px,seed", [(0, 0), (6, 1), (6, 3)])
def test_send_vs_fall_finds_the_different_move_and_where_it_came_off(monkeypatch, tmp_path, noise_px, seed):
    holds, ids = _ladder_route()
    send = _climb(holds, ids, 16)
    # the fall attempt: slower, right hand onto hold 99 on move 5 (right hand to level 2),
    # then off after move 7 (of 16)
    fall = _climb(holds, ids, 7, speed=0.75, swap=(5, 99), fall=True)
    # pose jitter on every joint (the torso is ~70 px, so 6 px is about 9% of it). Seeds 1 and
    # 3 put the fall point a move late before the fall attempt's window stopped at hands-off.
    rng = np.random.default_rng(seed)
    send = (send[0] + rng.normal(0, noise_px, send[0].shape), send[1])
    fall = (fall[0] + rng.normal(0, noise_px, fall[0].shape), fall[1])
    s = _fake_compare(monkeypatch, tmp_path, {"a.mp4": send, "b.mp4": fall}, fell="b")

    km = s["key_move"]
    assert km["move"] == f"right hand to hold {ids[('r_hand', 2)]}"
    assert "the fall attempt used hold 99 for the right hand" in km["summary"]
    fp = s["fall_point"]
    # it did 7 moves, then came off going for the 8th: right foot to level 2
    r_foot2 = ids[('r_foot', 2)]
    assert fp["move"] == f"right foot to hold {r_foot2}"
    assert fp["reasons"] == [f"the fall attempt's right foot stayed on hold {ids[('r_foot', 1)]} "
                             f"instead of moving to hold {r_foot2}"]
    assert abs(fp["a_t"] - 8.3) < 0.4                     # A starts that move at 1 + 7 x 1 s
    reached = [m["move"] for m in s["moves"] if m["reached"]]
    assert reached[-1] == fp["move"] and len(reached) == 8   # its 7 moves, then the one it came off on
    assert all(m["b_s"] is None for m in s["moves"] if not m["reached"])
    # the fall attempt's partial sequence isn't reported as "only the send used ..." for the
    # holds above where it fell
    rh = next(q for q in s["hold_sequences"] if q["limb"] == "r_hand")
    assert rh["differences"] == [f"the send used hold {ids[('r_hand', 2)]} where the fall attempt used hold 99"]
    text = "\n".join(cc.report(s))
    assert "Most different move:" in text and "came off" in text and "not reached" in text
    import json
    json.dumps(s)


def test_two_sends_at_different_speeds_have_no_standout_move(monkeypatch, tmp_path):
    holds, ids = _ladder_route()
    s = _fake_compare(monkeypatch, tmp_path, {"a.mp4": _climb(holds, ids, 16),
                                              "b.mp4": _climb(holds, ids, 16, speed=0.8)}, fell=None)
    assert s["key_move"] is None and s["fall_point"] is None
    assert all(m["reached"] and m["b_s"] is not None for m in s["moves"])
    assert not any(m["fall"] for m in s["moves"]) and s["names"] == {"a": "A", "b": "B"}


def test_fell_a_describes_the_fall_attempt(monkeypatch, tmp_path):
    holds, ids = _ladder_route()
    fall = _climb(holds, ids, 7, swap=(5, 99), fall=True)
    s = _fake_compare(monkeypatch, tmp_path, {"a.mp4": fall, "b.mp4": _climb(holds, ids, 16)}, fell="a")
    assert s["names"] == {"a": "the fall attempt", "b": "the send"}
    assert all(m["reached"] for m in s["moves"])
    assert s["moves"][-1]["fall"]
    assert s["key_move"]["move"] == "right hand to hold 99"
    assert "the send used hold" in s["key_move"]["summary"]


def test_compare_rejects_a_bad_fell(tmp_path):
    with pytest.raises(ValueError):
        cc.compare("a.mp4", "b.mp4", {"holds": []}, tmp_path, fell="both")
