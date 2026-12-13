"""The scoring, checked against errors that were put in on purpose, and against evo."""

import numpy as np
import pytest

from fleet_score import ScoreError
from fleet_score.score import SECOND, Settings, fit, joined_at, score
from fleet_score.tracks import Track, matrices

T0 = 1_760_000_000 * SECOND
CORNERS = {"a": [(0, 0), (30, 0), (30, 20), (0, 20)], "b": [(30, 20), (30, 0), (60, 0), (60, 20)],
           "c": [(0, 20), (60, 20), (60, 40), (20, 40)]}


def quat(yaw):
    yaw = np.asarray(yaw, float)
    return np.stack([0 * yaw, 0 * yaw, np.sin(yaw / 2), np.cos(yaw / 2)], -1)


def turn(yaw):
    return matrices(quat(yaw))


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(np.broadcast_arrays(a, b)[0], -1, 0)
    bx, by, bz, bw = np.moveaxis(np.broadcast_arrays(a, b)[1], -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], -1)


def drive(corners, rate=10):
    """1 m/s through the corners, heading the way it drives."""
    corners = np.array(corners, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))])
    at = np.arange(0, s[-1], 1 / rate)
    p = np.stack([np.interp(at, s, corners[:, 0]), np.interp(at, s, corners[:, 1]), 0 * at], 1)
    d = np.diff(corners, axis=0)
    leg = np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(d) - 1)
    return Track(T0 + np.round(at * 1e9).astype(np.int64), p,
                 quat(np.arctan2(d[leg, 1], d[leg, 0])))


def moved(track, yaw=0.0, shift=(0, 0, 0), keep=None, scale=1.0):
    """The same path in another map frame."""
    keep = slice(None) if keep is None else keep
    return Track(track.t[keep], scale * track.p[keep] @ turn(yaw).T + shift,
                 quat_mul(quat(yaw), track.q)[keep])


@pytest.fixture
def truth():
    return {name: drive(c) for name, c in CORNERS.items()}


def pair(result, *names):
    return next(p for p in result["pairs"] if set(p["robots"]) == set(names))


def test_a_perfect_team_in_any_frame_scores_zero(truth):
    run = {n: moved(t, 2.3, (100, -50, 7)) for n, t in truth.items()}
    result, _ = score(truth, run, run)
    for r in result["robots"].values():
        assert (r["own_m"], r["team_m"]) == pytest.approx((0, 0), abs=1e-9)
        assert r["drift_percent"] == pytest.approx(0, abs=1e-6) and r["covered"] == 1
        assert r["turn_deg"] == pytest.approx(0, abs=1e-5)
    for p in result["pairs"]:
        assert p["map_offset_m"] == pytest.approx(0, abs=1e-9)
        assert p["shared_places_m"] == pytest.approx(0, abs=1e-9) and p["shared_route_m"] > 2
        assert p["joined_after_s"] == 0
    assert not result["notes"]


def test_a_shifted_map_shows_in_the_team_but_not_in_the_robot(truth):
    run = dict(truth, b=moved(truth["b"], shift=(0.6, 0.8, 0)))
    result, _ = score(truth, run)
    assert result["robots"]["b"]["own_m"] == pytest.approx(0, abs=1e-9)
    assert result["robots"]["b"]["team_m"] > 0.4
    assert pair(result, "a", "b")["map_offset_m"] == pytest.approx(1.0)
    assert pair(result, "a", "b")["shared_places_m"] == pytest.approx(1.0)
    assert pair(result, "a", "c")["map_offset_m"] == pytest.approx(0, abs=1e-9)
    assert pair(result, "a", "b")["joined_after_s"] is None


def test_a_turned_map(truth):
    run = dict(truth, b=moved(truth["b"], yaw=np.radians(3)))
    result, _ = score(truth, run)
    assert pair(result, "a", "b")["map_turn_deg"] == pytest.approx(3)
    # Robot b's map turns about the origin: a point r metres away moves 2 r sin(1.5 deg).
    both = np.concatenate([run["a"].p, run["b"].p])
    r = np.linalg.norm(both, axis=1)
    want = np.sqrt(np.mean((2 * r * np.sin(np.radians(1.5))) ** 2))
    assert pair(result, "a", "b")["map_offset_m"] == pytest.approx(want, rel=1e-6)


def test_maps_that_were_never_joined_get_a_note(truth):
    run = {n: moved(t, k * 1.3, (40 * k, 5, 0)) for k, (n, t) in enumerate(truth.items())}
    result, _ = score(truth, run)
    assert result["team"]["own_m"] == pytest.approx(0, abs=1e-9)
    assert any("one frame" in note for note in result["notes"])


def test_drift_is_a_share_of_the_distance():
    """Wheels that measure 2 % too much, on a straight road."""
    truth = {"a": drive([(0, 0), (100, 0)])}
    result, _ = score(truth, {"a": moved(truth["a"], scale=1.02)})
    assert result["robots"]["a"]["drift_percent"] == pytest.approx(2.0, abs=0.01)


def test_scale_is_only_fitted_when_asked(truth):
    run = {n: moved(t, 0.4, (1, 2, 3), scale=0.25) for n, t in truth.items()}
    assert score(truth, run)[0]["team"]["team_m"] > 5
    result, _ = score(truth, run, run, settings=Settings(scale=True))
    assert result["team"]["team_m"] == pytest.approx(0, abs=1e-9)
    assert result["team"]["scale"] == pytest.approx(4)
    assert pair(result, "a", "b")["shared_places_m"] == pytest.approx(0, abs=1e-9)
    assert pair(result, "a", "b")["joined_after_s"] == 0


def test_a_lost_robot_is_not_rewarded(truth):
    """A short result is easy to get right, so it has to show."""
    n = len(truth["c"].t)
    run = dict(truth, c=moved(truth["c"], keep=np.arange(n) < 0.4 * n))
    result, _ = score(truth, run)
    assert result["robots"]["c"]["covered"] == pytest.approx(0.4, abs=0.01)
    assert any("c only covers 40 %" in note for note in result["notes"])
    result, _ = score(truth, {k: truth[k] for k in "ab"}, {k: truth[k] for k in "ab"})
    assert result["robots"]["c"]["covered"] == 0
    assert result["team"]["covered"] == pytest.approx(2 / 3)
    assert result["team"]["all_joined_after_s"] is None
    assert any("leaves it out" in note for note in result["notes"])


def test_gaps_are_not_guessed(truth):
    t = truth["a"].t - T0
    run = dict(truth, a=moved(truth["a"], keep=(t < 20 * SECOND) | (t > 40 * SECOND)))
    result, _ = score(truth, run)
    assert result["robots"]["a"]["covered"] == pytest.approx(0.75, abs=0.01)
    assert result["robots"]["a"]["team_m"] == pytest.approx(0, abs=1e-9)
    assert result["robots"]["a"]["drift_percent"] == pytest.approx(0, abs=1e-6)


def test_other_rates_and_clock_steps_are_fine(truth):
    run = {n: drive(CORNERS[n], rate=7.3) for n in truth}
    result, _ = score(truth, run)
    assert result["team"]["team_m"] < 0.01  # only corners are cut, by a few centimetres


def test_times_that_do_not_match(truth):
    late = {n: Track(t.t + 9999 * SECOND, t.p, t.q) for n, t in truth.items()}
    with pytest.raises(ScoreError, match="different times"):
        score(truth, late)


def live(truth, robot, until_s):
    """A robot that uses its own map frame until it joins the team."""
    track = truth[robot]
    own = moved(track, 1.1, (25, 9, 0))
    alone = (track.t - T0 < until_s * SECOND)[:, None]
    return Track(track.t, np.where(alone, own.p, track.p), np.where(alone, own.q, track.q))


def test_joining_times(truth):
    running = dict(truth, b=live(truth, "b", 23), c=live(truth, "c", 41))
    result, _ = score(truth, truth, running)
    assert pair(result, "a", "b")["joined_after_s"] == 23
    assert pair(result, "a", "c")["joined_after_s"] == 41
    assert pair(result, "b", "c")["joined_after_s"] == 41
    assert result["team"]["all_joined_after_s"] == 41
    error = pair(result, "a", "b")["live"]["error_m"]
    assert max(error[46:]) < 1e-6 < 5 < min(error[:40])


def test_joining_time_counts_from_the_start_of_the_drive(truth):
    """Some systems say nothing at all until the robots have found each other."""
    late = truth["b"].t - T0 >= 30 * SECOND
    result, _ = score(truth, truth, dict(truth, b=moved(truth["b"], keep=late)))
    assert pair(result, "a", "b")["joined_after_s"] == 30


def test_disagreement_is_the_distance_error_between_the_robots(truth):
    running = dict(truth, b=moved(truth["b"], shift=(3, 4, 0)))
    result, _ = score(truth, truth, running)
    assert np.allclose(pair(result, "a", "b")["live"]["error_m"], 5.0)


def test_joined_for_good():
    t = np.arange(0, 100) * SECOND
    good = np.full(100, 0.1)
    assert joined_at(t, good, 1) == 0
    assert joined_at(t, good * 100, 1) is None
    bad_start = np.where(t < 30 * SECOND, 9, 0.1)
    assert joined_at(t, bad_start, 1) == 30 * SECOND
    relapse = np.where((t > 50 * SECOND) & (t < 70 * SECOND), 9, 0.1)  # a wrong match, later undone
    assert joined_at(t, relapse, 1) == 70 * SECOND
    blip = bad_start.copy()
    blip[60] = 9
    assert joined_at(t, blip, 1) == 30 * SECOND
    too_late = np.where(t < 97 * SECOND, 9, 0.1)
    assert joined_at(t, too_late, 1) is None
    assert joined_at(t[:0], good[:0], 1) is None


def test_a_camera_frame_is_allowed_for(truth):
    """Poses of the camera rather than the robot: turned by a fixed amount."""
    camera = np.array([-0.5, 0.5, -0.5, 0.5])
    run = {n: Track(t.t, t.p, quat_mul(t.q, camera)) for n, t in truth.items()}
    result, _ = score(truth, run, run)
    assert result["robots"]["a"]["drift_percent"] == pytest.approx(0, abs=1e-6)
    assert pair(result, "a", "b")["joined_after_s"] == 0
    assert any("camera frame" in note for note in result["notes"])


def test_missing_orientations_are_not_trusted(truth):
    run = {n: Track(t.t, t.p, np.tile([0.0, 0, 0, 1], (len(t.t), 1))) for n, t in truth.items()}
    result, _ = score(truth, run, run)
    assert result["robots"]["a"]["drift_percent"] is None
    assert pair(result, "a", "b")["live"] is None
    assert result["team"]["team_m"] == pytest.approx(0, abs=1e-9)
    assert any("orientations" in note for note in result["notes"])


def test_a_straight_drive_cannot_place_a_map():
    truth = {"a": drive([(0, 0), (50, 0)]), "b": drive([(20, 0), (20, 30), (50, 30)])}
    result, _ = score(truth, truth)
    assert result["pairs"][0]["map_offset_m"] is None
    assert result["pairs"][0]["shared_places_m"] == pytest.approx(0, abs=1e-9)
    assert any("straight line" in note for note in result["notes"])


def test_robots_that_never_shared_a_place():
    truth = {"a": drive([(0, 0), (30, 0), (30, 9)]), "b": drive([(0, 90), (30, 90), (30, 99)])}
    p = score(truth, truth)[0]["pairs"][0]
    assert p["shared_places_m"] is None and p["shared_route_m"] == 0


def noisy(rng, n=400):
    """A random 3D walk and a bad estimate of it."""
    t = T0 + np.arange(n) * SECOND // 10
    p = np.cumsum(rng.normal(size=(n, 3)), 0)
    q = np.cumsum(rng.normal(0, 0.05, size=(n, 4)), 0) + [0, 0, 0, 3]
    frame = rng.normal(size=4)
    frame /= np.linalg.norm(frame)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    wrong = p + np.cumsum(rng.normal(0, 0.1, size=(n, 3)), 0)
    return Track(t, p, q), Track(t, 0.7 * wrong @ matrices(frame).T + rng.normal(size=3) * 20,
                                 quat_mul(frame, q))


@pytest.mark.parametrize("scale", [False, True])
def test_the_same_numbers_as_evo(scale):
    metrics = pytest.importorskip("evo.core.metrics")
    trajectory = pytest.importorskip("evo.core.trajectory")

    def ape(reference, estimate):
        def to_evo(track, t):
            return trajectory.PoseTrajectory3D(track[0].copy(), track[1][:, [3, 0, 1, 2]].copy(), t)
        t = np.arange(len(reference[0]), dtype=float)
        reference, estimate = to_evo(reference, t), to_evo(estimate, t)
        estimate.align(reference, correct_scale=scale)
        metric = metrics.APE(metrics.PoseRelation.translation_part)
        metric.process_data((reference, estimate))
        return metric.get_statistic(metrics.StatisticsType.rmse)

    rng = np.random.default_rng(5)
    made = {name: noisy(rng) for name in "xyz"}
    truth, run = ({n: pair[k] for n, pair in made.items()} for k in (0, 1))
    result, _ = score(truth, run, settings=Settings(scale=scale))
    for name in made:
        want = ape((truth[name].p, truth[name].q), (run[name].p, run[name].q))
        assert result["robots"][name]["own_m"] == pytest.approx(want, rel=1e-9) and want > 0.1
    # The team error is evo's error for all robots put one after the other.
    joined = [tuple(np.concatenate([getattr(s[n], k) for n in made]) for k in "pq")
              for s in (truth, run)]
    assert result["team"]["team_m"] == pytest.approx(ape(*joined), rel=1e-9)


def test_the_fit_is_the_best_one():
    """No small change of the fit may do better."""
    rng = np.random.default_rng(2)
    truth, run = noisy(rng)
    best = fit(run.p, truth.p)
    size = np.linalg.norm(best(run.p) - truth.p)
    for _ in range(50):
        other = turn(rng.normal(0, 0.01)) @ best.rotation
        shift = best.shift + rng.normal(0, 0.05, 3)
        assert np.linalg.norm(run.p @ other.T + shift - truth.p) > size


def test_a_mirrored_map_is_wrong():
    """It must not be flipped until it fits; no robot can do that."""
    truth, _ = noisy(np.random.default_rng(3))
    best = fit(truth.p * (-1, 1, 1), truth.p)
    assert np.linalg.det(best.rotation) == pytest.approx(1)
    assert np.linalg.norm(best(truth.p * (-1, 1, 1)) - truth.p, axis=1).mean() > 0.5
