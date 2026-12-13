"""Make example results to score:  python -m fleet_score.demo demo

Nothing here comes from a real SLAM system. Three robots drive through a building, and two
pretend results are made by adding errors to their true paths:

- strong_radio: the robots find each other early and their maps line up.
- weak_radio:   each robot does just as well by itself, but robot 2's map ends up shifted and
                turned, the robots join late, and robot 3 gets lost near the end.
"""

import csv
import sys
from pathlib import Path

import numpy as np

START = 1_760_000_000_000_000_000
ROUTES = {
    "robot1": [(2, 2), (20, 2), (20, 12), (2, 12), (2, 22), (19, 22)],
    "robot2": [(20, 21), (20, 12), (38, 12), (38, 22), (20, 22), (20, 4)],
    "robot3": [(20, 3), (20, 2), (38, 2), (38, 12), (2, 12), (2, 3)],
}
# The frame each robot's own map starts in: x, y (m) and heading (rad).
STARTS = {"robot1": (0, 0, 0), "robot2": (25, 9, 1.1), "robot3": (-8, 14, -2.0)}


def drive(corners, speed=1.0, dt=0.1):
    """Follow the corners with smooth turns. Returns x, y, heading for every time step."""
    corners = np.array(corners, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))])
    at = np.arange(0, s[-1], speed * dt)
    sharp = np.stack([np.interp(at, s, corners[:, k]) for k in (0, 1)], 1)
    pad = np.pad(sharp, ((10, 10), (0, 0)), mode="edge")
    smooth = np.stack([np.convolve(pad[:, k], np.ones(21) / 21, "valid") for k in (0, 1)], 1)
    step = np.gradient(smooth, axis=0)
    return np.column_stack([smooth, np.unwrap(np.arctan2(step[:, 1], step[:, 0]))])


def place(pose, frame):
    """Move x, y, heading rows by a frame given the same way."""
    x, y, a = frame
    c, s = np.cos(a), np.sin(a)
    return np.column_stack([x + c * pose[:, 0] - s * pose[:, 1],
                            y + s * pose[:, 0] + c * pose[:, 1], pose[:, 2] + a])


def wander(pose, size, seed):
    """Slowly changing errors, like those left over after a good SLAM run."""
    rng = np.random.default_rng(seed)
    n = len(pose)
    noise = [np.interp(np.arange(n), np.linspace(0, n, 9), rng.normal(0, size, 9))
             for _ in range(2)]
    turn = np.interp(np.arange(n), np.linspace(0, n, 9), rng.normal(0, 0.01, 9))
    return pose + np.column_stack([*noise, turn])


def write(path, pose, keep=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        for k, (x, y, a) in enumerate(pose):
            if keep is None or keep[k]:
                t = START + k * 100_000_000
                file.write(f"{t // 10**9}.{t % 10**9:09d} {x:.4f} {y:.4f} 0 "
                           f"0 0 {np.sin(a / 2):.8f} {np.cos(a / 2):.8f}\n")


def make(folder):
    folder = Path(folder)
    truth = {name: drive(corners) for name, corners in ROUTES.items()}
    for name, pose in truth.items():
        write(folder / "truth" / f"{name}.tum", pose)
    runs = {
        "strong_radio": {"joined": {"robot2": 14, "robot3": 9}, "wrong": {}, "lost": {},
                         "arrived": 0.9},
        "weak_radio": {"joined": {"robot2": 41, "robot3": 27},
                       "wrong": {"robot2": (0.9, -0.5, 0.03)}, "lost": {"robot3": 60},
                       "arrived": 0.25},
    }
    for run, how in runs.items():
        for k, (name, pose) in enumerate(truth.items()):
            found = place(wander(pose, 0.06, seed=k), how["wrong"].get(name, (0, 0, 0)))
            seconds = np.arange(len(pose)) / 10
            keep = seconds < how["lost"].get(name, np.inf)
            write(folder / run / f"{name}.tum", found, keep)
            # Before joining, a robot only knows its own map, which starts somewhere else.
            alone = (seconds < how["joined"].get(name, 0))[:, None]
            live = np.where(alone, place(found, STARTS[name]), found)
            write(folder / run / "live" / f"{name}.tum", live, keep)
        _messages(folder / run / "messages.csv", how["arrived"])
    return folder


def _messages(path, share):
    """A table in the format of fleet-radio."""
    with open(path, "w", encoding="utf-8", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(["from", "to", "topic", "sent", "arrived", "bytes_sent", "bytes_arrived",
                        "airtime_s"])
        for a in ROUTES:
            for b in ROUTES:
                if a != b:
                    got = round(150 * share)
                    table.writerow([a, b, "points", 150, got, 150 * 7300, got * 7300,
                                    f"{got * 7300 * 8 / 2e6:.3f}"])


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "demo")
    if target.exists():
        sys.exit(f"{target} already exists.")
    make(target)
    name = target.as_posix()
    print(f"Wrote {name}. Now try:\n"
          f"  fleet-score {name}/truth {name}/strong_radio {name}/weak_radio -o {name}/score")
