"""Show a score as text, and save it as tables."""

import csv
import json


def metres(value):
    return "-" if value is None else f"{value:.2f} m" if value < 100 else f"{value:.0f} m"


def _with(value, form):
    return "-" if value is None else form.format(value)


def print_run(name, result):
    print(f"\n{name}\n{'=' * len(name)}")
    print("                   own error   team error    drift   turn error   covered")
    for robot, r in result["robots"].items():
        print(f"  {robot:14s} {metres(r['own_m']):>11s}  {metres(r['team_m']):>11s}  "
              f"{_with(r['drift_percent'], '{:.1f} %'):>7s}  "
              f"{_with(r['turn_deg'], '{:.1f} deg'):>11s}  {100 * r['covered']:6.0f} %")
    team = result["team"]
    print(f"  {'whole team':14s} {metres(team['own_m']):>11s}  {metres(team['team_m']):>11s}  "
          f"{'':>7s}  {'':>11s}  {100 * team['covered']:6.0f} %")
    if result["pairs"]:
        print("\n                        maps lie     turned    at shared places    joined after")
        for p in result["pairs"]:
            shared = metres(p["shared_places_m"])
            if p["shared_places_m"] is not None:
                shared += f" ({p['shared_route_m']:.0f} m)"
            joined = ("no live data" if p["live"] is None else "never" if p["joined_after_s"] is None
                      else f"{p['joined_after_s']:.0f} s")
            print(f"  {' - '.join(p['robots']):19s} {metres(p['map_offset_m']):>8s}  "
                  f"{_with(p['map_turn_deg'], '{:.1f} deg'):>9s}  {shared:>18s}  {joined:>14s}")
    data = result["data"]
    if data:
        print(f"\n  Data: {data['arrived_mb']:.1f} of {data['offered_mb']:.1f} MB arrived, "
              f"{data['messages_arrived']} of {data['messages_sent']} messages, "
              f"{data['airtime_s']:.1f} s on the air")
    for note in result["notes"]:
        print(f"\n  Note: {note}")


def print_comparison(results):
    """One line per run, so that a trade-off between data and accuracy shows."""
    print("\nAll runs together\n=================")
    width = max(len(name) for name in results)
    print(f"  {'':{width}s}   own error   team error   worst map offset   all joined   covered"
          "   data arrived")
    for name, result in results.items():
        team, data = result["team"], result["data"]
        joined = ("-" if not team["has_live"] else "never" if team["all_joined_after_s"] is None
                  else f"{team['all_joined_after_s']:.0f} s")
        arrived = f"{data['arrived_mb']:.1f} MB" if data else "-"
        print(f"  {name:{width}s}  {metres(team['own_m']):>10s}   {metres(team['team_m']):>10s}   "
              f"{metres(team['worst_map_offset_m']):>16s}   {joined:>10s}  "
              f"{100 * team['covered']:6.0f} %   {arrived:>12s}")


def save(folder, results):
    """scores.json holds everything; the two tables open in any spreadsheet."""
    (folder / "scores.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8",
                                        newline="\n")
    columns = ["own_m", "team_m", "worst_m", "turn_deg", "drift_percent", "covered"]
    _table(folder / "robots.csv", ["run", "robot", *columns],
           [[run, robot, *(r[c] for c in columns)]
            for run, result in results.items() for robot, r in result["robots"].items()])
    columns = ["map_offset_m", "map_turn_deg", "shared_places_m", "shared_route_m",
               "joined_after_s"]
    _table(folder / "pairs.csv", ["run", "robot_a", "robot_b", *columns],
           [[run, *p["robots"], *(p[c] for c in columns)]
            for run, result in results.items() for p in result["pairs"]])


def _table(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(header)
        for row in rows:
            table.writerow(["" if v is None else f"{v:.4f}" if isinstance(v, float) else v
                            for v in row])
