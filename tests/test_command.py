"""The command a user types, on files on disk."""

import csv
import json

import numpy as np
import pytest

from fleet_score import ScoreError, demo
from fleet_score.cli import main
from fleet_score.tracks import Track, read_tum


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = demo.make(tmp_path_factory.mktemp("x") / "demo")
    assert main([str(folder / "truth"), str(folder / "strong_radio"), str(folder / "weak_radio"),
                 "-o", str(folder / "score")]) == 0
    return folder


def test_demo_numbers(made):
    """What the demo put in must come out again."""
    results = json.loads((made / "score" / "scores.json").read_text())
    strong, weak = results["strong_radio"], results["weak_radio"]
    assert strong["team"]["all_joined_after_s"] == 14
    assert [p["joined_after_s"] for p in weak["pairs"]] == [41, 27, 41]
    assert strong["team"]["own_m"] == pytest.approx(weak["team"]["own_m"], abs=0.02)
    assert weak["team"]["team_m"] > 4 * strong["team"]["team_m"]
    assert weak["pairs"][0]["map_turn_deg"] == pytest.approx(np.degrees(0.03), abs=0.2)
    assert weak["robots"]["robot3"]["covered"] == pytest.approx(0.81, abs=0.01)
    assert strong["data"]["messages_sent"] == 900
    assert strong["data"]["arrived_mb"] == pytest.approx(6 * 135 * 7300 / 1e6)


def test_tables_and_pictures(made):
    results = json.loads((made / "score" / "scores.json").read_text())
    rows = list(csv.DictReader((made / "score" / "robots.csv").open()))
    assert len(rows) == 6
    for row in rows:
        want = results[row["run"]]["robots"][row["robot"]]["team_m"]
        assert float(row["team_m"]) == pytest.approx(want, abs=1e-4)
    assert len(list(csv.DictReader((made / "score" / "pairs.csv").open()))) == 6
    pictures = {p.name for p in (made / "score").glob("*.png") if p.stat().st_size > 5000}
    assert pictures == {f"{k}_{n}_{w}.png" for k, n in ((1, "strong_radio"), (2, "weak_radio"))
                        for w in ("paths", "joining")}


def test_text(made, capsys):
    assert main([str(made / "truth"), str(made / "weak_radio")]) == 0
    text = capsys.readouterr().out
    for part in ("robot1 - robot2", "41 s", "Data: ", "robot3 only covers 81 %"):
        assert part in text
    assert "All runs together" not in text


def test_a_bag2fleet_folder_as_truth(made, tmp_path, capsys):
    (tmp_path / "fleet" / "answers").mkdir(parents=True)
    (tmp_path / "fleet" / "fleet.json").write_text('{"positions_from": "/odom"}')
    for path in (made / "truth").iterdir():
        (tmp_path / "fleet" / "answers" / path.name).write_bytes(path.read_bytes())
    (tmp_path / "fleet" / "answers" / "meetings.csv").write_text("not,a,track\n")
    assert main([str(tmp_path / "fleet"), str(made / "strong_radio")]) == 0
    assert "come from /odom" in capsys.readouterr().out


def test_only_final_paths(made, tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    for k in (1, 2):
        (run / f"robot{k}.txt").write_bytes((made / "strong_radio" / f"robot{k}.tum").read_bytes())
    assert main([str(made / "truth"), str(run), "-o", str(tmp_path / "s")]) == 0
    text = capsys.readouterr().out
    assert "no live data" in text and "robot3 has no usable result" in text and "Data:" not in text
    assert {p.name for p in (tmp_path / "s").glob("*.png")} == {"run_paths.png"}


def test_two_runs_with_the_same_name(made, tmp_path):
    for where in ("one", "two"):
        (tmp_path / where).mkdir()
        (tmp_path / where / "run").mkdir()
        for path in (made / "strong_radio").glob("*.tum"):
            (tmp_path / where / "run" / path.name).write_bytes(path.read_bytes())
    assert main([str(made / "truth"), str(tmp_path / "one" / "run"), str(tmp_path / "two" / "run"),
                 "-o", str(tmp_path / "s")]) == 0
    assert len(json.loads((tmp_path / "s" / "scores.json").read_text())) == 2
    assert len(list((tmp_path / "s").glob("*_paths.png"))) == 2


@pytest.mark.parametrize("args, text", [
    (["{d}/none", "{d}/weak_radio"], "no true positions"),
    (["{d}/truth", "{d}/none"], "There is no folder"),
    (["{d}/truth", "{d}/score"], "one file per robot"),
    (["{d}/truth", "{d}/weak_radio", "-o", "{d}/score"], "already exists"),
    (["{d}/truth", "{d}/weak_radio", "--meet", "0"], "must be more than 0"),
    (["{d}/truth", "{d}/weak_radio", "{d}/weak_radio"], "given twice"),
])
def test_mistakes_get_a_plain_answer(made, capsys, args, text):
    assert main([a.replace("{d}", str(made)) for a in args]) == 1
    assert text in capsys.readouterr().err


def test_a_wrong_table(made, tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "robot1.tum").write_bytes((made / "truth" / "robot1.tum").read_bytes())
    (run / "messages.csv").write_text("a,b\n1,2\n")
    assert main([str(made / "truth"), str(run)]) == 1
    assert "not a table made by fleet-radio" in capsys.readouterr().err


def test_reading(tmp_path):
    path = tmp_path / "a.tum"
    path.write_text("# t x y z qx qy qz qw\n1760000000.123456789 1 2 3 0 0 0 2\n\n"
                    "1760000000.023456789,0,0,0,0,0,0,1\n")
    track = read_tum(path)
    assert track.t.tolist() == [1760000000_023456789, 1760000000_123456789]
    assert track.p[1].tolist() == [1, 2, 3] and track.q[1].tolist() == [0, 0, 0, 1]
    for bad in ("1 2 3\n", "1 2 3 4 0 0 0 x\n", "1 nan 0 0 0 0 0 1\n"):
        path.write_text("0 0 0 0 0 0 0 1\n" + bad)
        with pytest.raises(ScoreError, match="line 2"):
            read_tum(path)
    path.write_text("0 0 0 0 0 0 0 1\n")
    with pytest.raises(ScoreError, match="at least two"):
        read_tum(path)


def test_looking_up_a_moment():
    half = np.sqrt(0.5)
    track = Track([0, 10, 1000], [[0, 0, 0], [10, 0, 0], [20, 0, 0]],
                  [[0, 0, 0, 1], [0, 0, -half, -half], [0, 0, half, half]])
    p, q, known = track.at([-1, 0, 5, 10, 500, 1000, 1001], max_gap=100)
    assert known.tolist() == [False, True, True, True, False, True, False]
    assert p[2].tolist() == [5, 0, 0]
    assert np.allclose(q[2], [0, 0, np.sin(np.pi / 8), np.cos(np.pi / 8)])  # the short way round
