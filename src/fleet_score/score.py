"""The scoring. Everything here works on tracks in memory; nothing is printed or saved.

Two kinds of error matter for a team, and they are kept apart:

- own error:  each robot's path fitted to the truth by itself. Is the robot right?
- team error: all paths fitted to the truth together, as one rigid piece. Are the robots
  right about each other as well?

A team can have perfect own errors and still be useless, because the maps do not line up.
"""

from dataclasses import dataclass

import numpy as np

from . import ScoreError
from .tracks import angles, matrices

SECOND = 1_000_000_000


@dataclass(frozen=True)
class Settings:
    meet_m: float = 3.0      # robots this close count as having been at the same place
    segment_m: float = 10.0  # drift is measured over pieces of this length
    joined_m: float = 1.0    # robots count as joined once they agree this well
    max_gap_s: float = 1.0   # do not guess positions inside gaps longer than this
    scale: bool = False      # also fit the size, for a single camera


@dataclass
class Fit:
    """truth = scale * rotation * estimate + shift"""

    rotation: np.ndarray
    shift: np.ndarray
    scale: float
    straight: bool  # driven in a line, so the turn around that line is anyone's guess

    def __call__(self, p):
        return self.scale * p @ self.rotation.T + self.shift


def fit(estimate, truth, scale=False):
    """Best rigid fit (Umeyama 1991), the same one evo uses."""
    a, b = estimate.mean(0), truth.mean(0)
    u, d, vt = np.linalg.svd((truth - b).T @ (estimate - a) / len(estimate))
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1
    rotation = u @ np.diag(sign) @ vt
    spread = ((estimate - a) ** 2).sum(1).mean()
    size = float((d * sign).sum() / spread) if scale and spread > 0 else 1.0
    width = np.sqrt(np.linalg.eigvalsh(np.cov(truth.T))[::-1].clip(0))
    return Fit(rotation, b - size * rotation @ a, size,
               bool(width[1] < max(0.1, 0.02 * width[0])))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


class _Robot:
    """One robot's estimate, looked up at the times of its true positions."""

    def __init__(self, truth, estimate, settings):
        gap = round(settings.max_gap_s * SECOND)
        p, q, known = estimate.at(truth.t, gap)
        self.truth, self.estimate = truth, estimate
        self.covered = float(known.mean())
        self.t, self.p, self.true_p = truth.t[known], p[known], truth.p[known]
        self.r, self.true_r = matrices(q[known]), matrices(truth.q[known])
        hop = np.linalg.norm(np.diff(truth.p, axis=0), axis=1)
        self.driven = np.concatenate([[0], np.cumsum(hop)])[known]
        self.enough = len(self.t) >= 3
        if not self.enough:
            return
        self.own = fit(self.p, self.true_p, settings.scale)
        self.mount, self.turned, self.oriented = _mounting(self)


def _mounting(robot):
    """A constant turn between the two body frames, such as camera against robot.

    Returns the turn, its size in degrees, and whether the orientations make sense at all.
    """
    if robot.own.straight:
        return np.eye(3), 0.0, True
    turn = np.swapaxes(robot.own.rotation @ robot.r, 1, 2) @ robot.true_r
    u, _, vt = np.linalg.svd(turn.mean(0))
    mean = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    size = float(angles(mean))
    left = np.median(angles(np.swapaxes(turn, 1, 2) @ mean))
    # Small turns are real errors and stay in. Large ones are a different convention.
    return (mean if size > 15 else np.eye(3)), size, bool(left < 20)


def _drift(robot, settings):
    """Average error over pieces of the route, in percent of the distance driven."""
    if not robot.oriented:
        return None
    s = robot.driven
    starts = np.unique(np.searchsorted(s, np.arange(s[0], s[-1] - settings.segment_m, 1.0)))
    if not len(starts):
        return None
    ends = np.searchsorted(s, s[starts] + settings.segment_m)
    good = ends < len(s)
    starts, ends = starts[good], ends[good]
    if not len(starts):
        return None
    r = robot.r @ robot.mount
    moved = np.einsum("nji,nj->ni", r[starts], robot.p[ends] - robot.p[starts]) * robot.own.scale
    true = np.einsum("nji,nj->ni", robot.true_r[starts], robot.true_p[ends] - robot.true_p[starts])
    return float(100 * np.mean(np.linalg.norm(moved - true, axis=1) / (s[ends] - s[starts])))


def _thin(p, step):
    keep = [0]
    for i in range(1, len(p)):
        if np.linalg.norm(p[i] - p[keep[-1]]) >= step:
            keep.append(i)
    return np.array(keep)


def _shared_places(a, b, settings):
    """At places both robots visited: how far do their maps disagree? (metres, RMS)

    The true step from robot a's position to robot b's is known. Each robot's map says how
    long and which way that step is. Only positions are used, not orientations.
    """
    step = settings.meet_m / 3
    ia, ib = _thin(a.true_p, step), _thin(b.true_p, step)
    nearest, distance = [], []
    for k in range(0, len(ia), 512):
        d = np.linalg.norm(a.true_p[ia[k:k + 512], None] - b.true_p[None, ib], axis=2)
        nearest.append(d.argmin(1))
        distance.append(d.min(1))
    close = np.concatenate(distance) <= settings.meet_m
    if not close.any():
        return None, 0.0
    ia, ib = ia[close], ib[np.concatenate(nearest)[close]]
    true = b.true_p[ib] - a.true_p[ia]
    believed = b.p[ib] - a.p[ia]
    views = [np.linalg.norm(x.own.scale * believed @ x.own.rotation.T - true, axis=1)
             for x in (a, b) if not x.own.straight]
    return (rms(np.mean(views, axis=0)) if views else None), float(close.sum() * step)


def _map_offset(a, b):
    """How far apart the two maps lie: metres (RMS over both routes) and degrees."""
    if a.own.straight or b.own.straight:
        return None, None
    points = np.concatenate([a.p, b.p])
    apart = np.linalg.norm(a.own(points) - b.own(points), axis=1)
    return rms(apart), float(angles(a.own.rotation.T @ b.own.rotation))


def disagreement(a, b, live_a, live_b, settings):
    """While running: how wrong was each robot about where the other one is?

    Returns (times, metres). It only uses both poses of the same moment, so a map that jumps
    when the robots join does no harm.
    """
    start = max(a.truth.t[0], b.truth.t[0])
    stop = min(a.truth.t[-1], b.truth.t[-1])
    t = np.arange(start, stop + 1, SECOND // 2)
    gap = round(settings.max_gap_s * SECOND)
    (pa, qa, ka), (pb, qb, kb) = live_a.at(t, gap), live_b.at(t, gap)
    (ta, ra, ca), (tb, rb, cb) = a.truth.at(t, gap), b.truth.at(t, gap)
    known = ka & kb & ca & cb
    t = t[known]
    if not len(t):
        return t, np.zeros(0)
    errors = []
    for robot, q, true_q, step, true in ((a, qa, ra, pb - pa, tb - ta),
                                         (b, qb, rb, pa - pb, ta - tb)):
        seen = np.einsum("nji,nj->ni", matrices(q[known]) @ robot.mount,
                         step[known] * robot.own.scale)
        real = np.einsum("nji,nj->ni", matrices(true_q[known]), true[known])
        errors.append(np.linalg.norm(seen - real, axis=1))
    return t, np.mean(errors, axis=0)


def joined_at(t, error, limit):
    """The first moment from which the robots agree for good, or None.

    "For good" allows 5 % of later moments to be worse, and asks for at least 5 seconds.
    """
    if not len(t):
        return None
    good = error <= limit
    left = np.arange(len(t), 0, -1)
    share = np.cumsum(good[::-1])[::-1] / left
    for i in np.flatnonzero(good & (share >= 0.95)):
        return int(t[i]) if t[-1] - t[i] >= 5 * SECOND else None
    return None


def _data(messages):
    """What the robots sent, from fleet-radio's messages.csv rows."""
    if not messages:
        return None
    total = {name: sum(float(m[name] or 0) for m in messages)
             for name in ("bytes_sent", "bytes_arrived", "airtime_s", "sent", "arrived")}
    by_robot = {}
    for m in messages:
        by_robot[m["from"]] = by_robot.get(m["from"], 0) + float(m["bytes_arrived"] or 0)
    return {"offered_mb": total["bytes_sent"] / 1e6, "arrived_mb": total["bytes_arrived"] / 1e6,
            "airtime_s": total["airtime_s"], "messages_sent": int(total["sent"]),
            "messages_arrived": int(total["arrived"]),
            "arrived_mb_from": {r: v / 1e6 for r, v in sorted(by_robot.items())}}


def score(truth, final, live=None, messages=None, settings=Settings()):
    """Compare one SLAM result with the truth. Returns plain dictionaries and numbers."""
    live = live or {}
    robots = {name: _Robot(truth[name], final[name], settings) for name in truth if name in final}
    usable = {n: r for n, r in robots.items() if r.enough}
    if not usable:
        raise ScoreError("The result and the true positions are from different times. Were the "
                         "same clock and the same recording used?")
    everything = fit(np.concatenate([r.p for r in usable.values()]),
                     np.concatenate([r.true_p for r in usable.values()]), settings.scale)
    out = {"robots": {}, "pairs": [], "notes": [], "data": _data(messages)}
    all_errors = []
    for name in truth:
        robot = usable.get(name)
        if robot is None:
            out["robots"][name] = {"covered": robots[name].covered if name in robots else 0.0,
                                   "own_m": None, "team_m": None, "turn_deg": None,
                                   "drift_percent": None, "worst_m": None}
            out["notes"].append(f"{name} has no usable result, so the team score leaves it out.")
            continue
        own = np.linalg.norm(robot.own(robot.p) - robot.true_p, axis=1)
        team = np.linalg.norm(everything(robot.p) - robot.true_p, axis=1)
        all_errors.append(team)
        turn = angles(np.swapaxes(robot.own.rotation @ robot.r @ robot.mount, 1, 2) @ robot.true_r)
        out["robots"][name] = {
            "covered": robot.covered, "own_m": rms(own), "team_m": rms(team),
            "worst_m": float(team.max()),
            "turn_deg": float(np.mean(turn)) if robot.oriented and not robot.own.straight else None,
            "drift_percent": _drift(robot, settings)}
        if robot.covered < 0.95:
            out["notes"].append(f"{name} only covers {100 * robot.covered:.0f} % of its drive. Its "
                                "errors say nothing about the rest.")
        if not robot.oriented:
            out["notes"].append(f"{name}'s orientations do not match its movement, so drift and "
                                "joining times are left out.")
        elif robot.turned > 15:
            out["notes"].append(f"{name}'s poses are turned by a steady {robot.turned:.0f} degrees, "
                                "as with a camera frame. This is allowed for.")
        if robot.own.straight:
            out["notes"].append(f"{name} drove in a straight line, so its map offset cannot be "
                                "judged.")
    names = list(usable)
    start = min(int(t.t[0]) for t in truth.values())
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            a, b = usable[x], usable[y]
            offset, turned = _map_offset(a, b)
            places, metres = _shared_places(a, b, settings)
            pair = {"robots": [x, y], "map_offset_m": offset, "map_turn_deg": turned,
                    "shared_places_m": places, "shared_route_m": metres,
                    "joined_after_s": None, "live": None}
            if x in live and y in live and a.oriented and b.oriented:
                t, error = disagreement(a, b, live[x], live[y], settings)
                moment = joined_at(t, error, settings.joined_m)
                pair["joined_after_s"] = None if moment is None else (moment - start) / 1e9
                pair["live"] = {"t_s": ((t - start) / 1e9).tolist(), "error_m": error.tolist()}
            out["pairs"].append(pair)
    out["team"] = {
        "team_m": rms(np.concatenate(all_errors)),
        "own_m": rms(np.concatenate([np.linalg.norm(r.own(r.p) - r.true_p, axis=1)
                                     for r in usable.values()])),
        "covered": float(np.mean([out["robots"][n]["covered"] for n in truth])),
        "scale": everything.scale, "has_live": bool(live)}
    offsets = [p["map_offset_m"] for p in out["pairs"] if p["map_offset_m"] is not None]
    out["team"]["worst_map_offset_m"] = max(offsets, default=None)
    joins = [p["joined_after_s"] for p in out["pairs"]]
    out["team"]["all_joined_after_s"] = (
        max(joins) if joins and None not in joins and len(names) == len(truth) else None)
    if out["team"]["team_m"] > max(2.0, 5 * out["team"]["own_m"]):
        out["notes"].append("The robots' maps do not seem to share one frame. If your system "
                            "joins them, save the paths in the joined map's frame.")
    fits = {"team": everything, "robots": usable}
    return out, fits
