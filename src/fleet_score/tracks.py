"""Trajectories: reading them, and asking where a robot was at any time."""

import json
from pathlib import Path

import numpy as np

from . import ScoreError

ENDINGS = (".tum", ".txt")


class Track:
    """t in whole nanoseconds, p in metres, q as x, y, z, w."""

    def __init__(self, t, p, q):
        order = np.argsort(t, kind="stable")
        t, p, q = np.asarray(t, np.int64)[order], np.asarray(p, float)[order], \
            np.asarray(q, float)[order]
        new = np.concatenate([[True], np.diff(t) > 0])  # keep one pose per moment
        self.t, self.p, self.q = t[new], p[new], q[new]
        size = np.linalg.norm(self.q, axis=1, keepdims=True)
        self.q = np.where(size > 0, self.q / np.where(size > 0, size, 1), (0.0, 0, 0, 1))

    def at(self, times, max_gap):
        """(positions, quaternions, known) at the given times, interpolated.

        known is False before the start, after the end, and inside gaps longer than
        max_gap nanoseconds, where nobody can say where the robot thought it was.
        """
        times = np.asarray(times, np.int64)
        after = np.clip(np.searchsorted(self.t, times), 1, max(len(self.t) - 1, 1))
        if len(self.t) == 1:
            same = times == self.t[0]
            return np.repeat(self.p, len(times), 0), np.repeat(self.q, len(times), 0), same
        before = after - 1
        gap = self.t[after] - self.t[before]
        part = ((times - self.t[before]) / gap)[:, None]
        exact = (times == self.t[before]) | (times == self.t[after])
        known = (times >= self.t[0]) & (times <= self.t[-1]) & ((gap <= max_gap) | exact)
        p = self.p[before] + part * (self.p[after] - self.p[before])
        return p, _slerp(self.q[before], self.q[after], part), known


def _slerp(a, b, part):
    dot = (a * b).sum(1, keepdims=True)
    b, dot = np.where(dot < 0, -b, b), np.abs(dot).clip(0, 1)
    angle = np.arccos(dot)
    near = angle < 1e-6
    sine = np.where(near, 1.0, np.sin(angle))
    q = np.where(near, (1 - part) * a + part * b,
                 (np.sin((1 - part) * angle) * a + np.sin(part * angle) * b) / sine)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def matrices(q):
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def angles(r):
    """How far each rotation matrix turns, in degrees."""
    cosine = (np.trace(r, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def read_tum(path):
    """`time x y z qx qy qz qw` on each line, time in seconds."""
    t, rows = [], []
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError as error:
        raise ScoreError(f"Cannot read {path}: {error.strerror}.") from None
    for number, line in enumerate(lines, 1):
        parts = line.split("#")[0].replace(",", " ").split()
        if not parts:
            continue
        try:
            whole, _, part = parts[0].partition(".")
            # Keep every digit: a float cannot hold today's date in nanoseconds.
            t.append(round(float(parts[0]) * 1e9) if "e" in parts[0].lower()
                     else int(whole) * 1_000_000_000 + int((part + "0" * 9)[:9]))
            rows.append([float(v) for v in parts[1:8]])
            if len(rows[-1]) != 7 or not np.isfinite(rows[-1]).all():
                raise ValueError
        except ValueError:
            raise ScoreError(f"{path}, line {number}: expected "
                             "'time x y z qx qy qz qw'.") from None
    if len(t) < 2:
        raise ScoreError(f"{path} needs at least two positions.")
    rows = np.array(rows)
    return Track(t, rows[:, :3], rows[:, 3:])


def _files(folder):
    return {p.stem: p for p in sorted(Path(folder).iterdir())
            if p.suffix in ENDINGS} if Path(folder).is_dir() else {}


def read_truth(folder):
    """{robot: Track}, and what the truth was made from, if known."""
    folder, source = Path(folder), ""
    if (folder / "fleet.json").is_file():  # made by bag2fleet
        source = json.loads((folder / "fleet.json").read_text(encoding="utf-8")).get(
            "positions_from", "")
        folder = folder / "answers"
    files = _files(folder)
    if not files:
        raise ScoreError(f"There are no true positions (robot1.tum, ...) in {folder}.")
    return {name: read_tum(path) for name, path in files.items()}, source


def read_run(folder, robots):
    """One SLAM result: ({robot: final Track}, {robot: live Track})."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ScoreError(f"There is no folder {folder}.")
    final, live = _files(folder), _files(folder / "live")
    if not set(final) & set(robots):
        have = ", ".join(final) or "no .tum or .txt files"
        raise ScoreError(f"{folder} should hold one file per robot, named like the true "
                         f"positions ({', '.join(robots)}). It has {have}.")
    return tuple({r: read_tum(files[r]) for r in robots if r in files} for files in (final, live))
