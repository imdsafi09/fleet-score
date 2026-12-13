"""The fleet-score command."""

import argparse
import csv
import sys
from pathlib import Path

from . import ScoreError, __version__
from .report import print_comparison, print_run, save
from .score import Settings, score
from .tracks import read_run, read_truth

NEEDED = ("from", "sent", "arrived", "bytes_sent", "bytes_arrived", "airtime_s")


def _parser():
    p = argparse.ArgumentParser(
        prog="fleet-score",
        description="A scorecard for multi-robot SLAM: is each robot right, and do their maps "
                    "agree?")
    p.add_argument("truth", help="folder with the true positions: robot1.tum, robot2.tum, ... "
                                 "or a folder made by bag2fleet")
    p.add_argument("runs", nargs="+", metavar="run",
                   help="folder with a SLAM result, one file per robot; give several to compare")
    p.add_argument("-o", "--out", help="also save tables and pictures in this new folder")
    p.add_argument("--meet", type=float, default=3.0, metavar="M",
                   help="robots this close count as having been at the same place (default 3 m)")
    p.add_argument("--segment", type=float, default=10.0, metavar="M",
                   help="measure drift over pieces of this length (default 10 m)")
    p.add_argument("--joined", type=float, default=1.0, metavar="M",
                   help="robots count as joined once they agree this well (default 1 m)")
    p.add_argument("--max-gap", type=float, default=1.0, metavar="S",
                   help="longest gap to fill between two positions (default 1 s)")
    p.add_argument("--scale", action="store_true",
                   help="also fit the size of the map, for a single camera")
    p.add_argument("--version", action="version", version=f"fleet-score {__version__}")
    return p


def _messages(folder):
    """fleet-radio's table, if the run has one."""
    path = Path(folder) / "messages.csv"
    if not path.is_file():
        return None
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if rows and not set(NEEDED) <= set(rows[0]):
        raise ScoreError(f"{path} is not a table made by fleet-radio.")
    return rows


def _names(runs):
    """Short names, longer only where two runs would share one."""
    paths = [Path(r) for r in runs]
    names = [p.resolve().name for p in paths]
    return [n if names.count(n) == 1 else p.as_posix() for n, p in zip(names, paths)]


def run(args):
    for option in ("meet", "segment", "joined", "max_gap"):
        if getattr(args, option) <= 0:
            raise ScoreError(f"--{option.replace('_', '-')} must be more than 0.")
    out = Path(args.out) if args.out else None
    if out and out.exists():
        raise ScoreError(f"{out} already exists. Choose another name with -o.")
    names = _names(args.runs)
    if len(set(names)) < len(names):
        raise ScoreError("The same result is given twice.")
    settings = Settings(args.meet, args.segment, args.joined, args.max_gap, args.scale)
    truth, source = read_truth(args.truth)
    if source:
        print(f"The true positions come from {source}. The scores cannot be better than that.")
    results, fits = {}, {}
    for name, folder in zip(names, args.runs):
        final, live = read_run(folder, list(truth))
        try:
            results[name], fits[name] = score(truth, final, live, _messages(folder), settings)
        except ScoreError as error:
            raise ScoreError(f"{folder}: {error}") from None
        print_run(name, results[name])
    if len(results) > 1:
        print_comparison(results)
    if out:
        out.mkdir(parents=True)
        save(out, results)
        _pictures(out, truth, results, fits, settings)
        print(f"\nSaved in {out}")


def _pictures(out, truth, results, fits, settings):
    try:
        from . import plot
    except ImportError:
        print("\n(No pictures: install matplotlib to get them.)")
        return
    for k, (name, result) in enumerate(results.items(), 1):
        short = "".join(c if c.isalnum() or c in "-_." else "_" for c in Path(name).name)
        short = f"{k}_{short}" if len(results) > 1 else short
        plot.paths(out / f"{short}_paths.png", name, truth, result, fits[name])
        plot.joining(out / f"{short}_joining.png", f"{name}: when did the robots find each other?",
                     result, settings.joined_m)


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        run(args)
    except ScoreError as error:
        print(f"\nerror: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
