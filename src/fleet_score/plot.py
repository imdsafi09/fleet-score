"""Pictures of a score. Needs matplotlib."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, SOFT, GRID, PALE = "#191919", "#666666", "#e6e6e6", "#b5b5b5"


def _clean(axis):
    axis.grid(color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.tick_params(colors=SOFT, labelsize=8, length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)


def paths(path, title, truth, result, fits):
    """One small map per robot: where it was, and where the team's joint map puts it."""
    names = list(truth)
    columns = 2 if len(names) == 4 else min(len(names), 3)
    rows = -(-len(names) // columns)
    everything = np.concatenate([t.p[:, :2] for t in truth.values()])
    wide, tall = np.ptp(everything, axis=0)
    panel = np.clip(4.2 * tall / max(wide, 1e-6), 2.2, 5.5)
    figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, panel * rows + 0.9),
                                squeeze=False, sharex=True, sharey=True, layout="constrained")
    figure.suptitle(title, color=INK, fontsize=13, x=0.02, ha="left")
    for k, axis in enumerate(axes.flat):
        _clean(axis)
        axis.set_aspect("equal")
        if k >= len(names):
            axis.set_visible(False)
            continue
        name = names[k]
        axis.plot(*truth[name].p[:, :2].T, color=PALE, linewidth=4, solid_capstyle="round")
        robot = fits["robots"].get(name)
        label = "no result"
        if robot is not None:
            placed = fits["team"](robot.p)
            # Do not draw a line across a gap the robot never reported.
            jump = np.diff(robot.t) > 1.5 * np.median(np.diff(robot.t)) + 1e9
            placed = np.insert(placed, np.flatnonzero(jump) + 1, np.nan, axis=0)
            axis.plot(*placed[:, :2].T, color=COLORS[k % len(COLORS)], linewidth=1.8)
            label = f"{result['robots'][name]['team_m']:.2f} m team error"
        axis.set_title(f"{name}   {label}", color=INK, fontsize=10, loc="left")
    for axis in axes[:, 0]:
        axis.set_ylabel("y (m)", color=SOFT, fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("x (m)", color=SOFT, fontsize=8)
    figure.legend([Line2D([], [], color=PALE, linewidth=4), Line2D([], [], color=SOFT, linewidth=1.8)],
                  ["true path", "where the team's map puts it"], loc="outside lower left", ncols=2,
                  frameon=False, fontsize=8, labelcolor=SOFT)
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)


def joining(path, title, result, limit):
    """How wrong the robots were about each other, over time. False if there is no live data."""
    pairs = [p for p in result["pairs"] if p["live"] and p["live"]["t_s"]]
    if not pairs:
        return False
    # With many pairs, colour the three that took longest and keep the others grey.
    late = sorted(pairs, key=lambda p: -np.inf if p["joined_after_s"] is None
                  else -p["joined_after_s"])[:3]
    colored = [p for p in pairs if p in late]
    figure, axis = plt.subplots(figsize=(9, 3.6), layout="constrained")
    _clean(axis)
    for p in pairs:
        t, error = np.array(p["live"]["t_s"]), np.array(p["live"]["error_m"])
        gaps = np.flatnonzero(np.diff(t) > 1.0) + 1
        t, error = np.insert(t, gaps, np.nan), np.insert(error, gaps, np.nan)
        color = COLORS[colored.index(p)] if p in colored else "#d4d4d4"
        axis.plot(t, np.maximum(error, 0.01), color=color, linewidth=2 if p in colored else 1.2,
                  zorder=3 if p in colored else 2, label=" - ".join(p["robots"])
                  if p in colored else None)
    axis.axhline(limit, color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    axis.text(1.0, limit, f" joined below {limit:g} m", color=INK, fontsize=8, va="center",
              transform=axis.get_yaxis_transform())
    axis.set_yscale("log")
    axis.minorticks_off()
    axis.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    axis.set_xlabel("time since the robots set off (s)", color=SOFT, fontsize=8)
    axis.set_ylabel("wrong about each other by (m)", color=SOFT, fontsize=8)
    axis.set_title(title, loc="left", color=INK, fontsize=12)
    handles, labels = axis.get_legend_handles_labels()
    if len(pairs) > len(colored):
        handles.append(Line2D([], [], color="#d4d4d4"))
        labels.append("other pairs")
    figure.legend(handles, labels, loc="outside lower left", ncols=4, frameon=False, fontsize=8,
                  labelcolor=SOFT)
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)
    return True
