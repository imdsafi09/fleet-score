# fleet-score

**A scorecard for multi-robot SLAM: is each robot right, and do their maps agree?**

A team of robots can fail in a way a single robot cannot. Every robot may know its own path to a
few centimetres while their maps sit a metre apart. Scoring robots one by one never shows this.
fleet-score does.

![The team's map puts robot 2 in the wrong place](docs/paths.png)

## Try it

```bash
git clone https://github.com/imdsafi09/fleet-score
cd fleet-score
pip install -e ".[plot]"

python -m fleet_score.demo demo
fleet-score demo/truth demo/strong_radio demo/weak_radio -o demo/score
```

The demo compares two **made-up** results:

```
                 own error   team error   worst map offset   all joined   covered   data arrived
  strong_radio      0.05 m       0.05 m             0.07 m         14 s     100 %         5.9 MB
  weak_radio        0.05 m       0.29 m             0.68 m         41 s      94 %         1.7 MB
```

Judged one by one, the robots do equally well in both. As a team, the second result is clearly
worse: robot 2's map is shifted and turned, the robots found each other late, and robot 3 got
lost near the end.

## Score your own result

You need two folders, with one file per robot and the same names in both:

```
truth/robot1.tum          where the robots really were, all in one frame
truth/robot2.tum
my_run/robot1.tum         where your SLAM says they were, in its joined map
my_run/robot2.tum
my_run/live/robot1.tum    optional: what each robot believed while driving
my_run/live/robot2.tum
my_run/messages.csv       optional: the table made by fleet-radio
```

```bash
fleet-score truth my_run
fleet-score truth run_a run_b run_c -o comparison        # compare, and save everything
```

The files are [TUM files](https://github.com/MichaelGrupp/evo/wiki/Formats): one
`time x y z qx qy qz qw` per line. [evo](https://github.com/MichaelGrupp/evo) can make them from a
ROS 2 bag. Times must come from the same clock, but the rates may differ.

## What the numbers mean

| For each robot | |
|---|---|
| own error | its path fitted to the truth by itself. The same number as evo's APE with alignment |
| team error | its path when the *whole team* is fitted to the truth as one rigid piece |
| drift | error built up over 10 m of driving, in percent |
| turn error | average error in direction |
| covered | how much of the drive has a result. A robot that gets lost early must not look good |

| For each pair of robots | |
|---|---|
| maps lie ... apart | how far one robot's map is displaced from the other's, along both their routes |
| at shared places | how much the two maps disagree where both robots have been, such as a door they both passed |
| joined after | when the robots knew where the other one was to within 1 m, and kept knowing it |

If *team error* is much larger than *own error*, look at how your robots join their maps, not at
their odometry. Joining times need the `live` files, because the final result is usually
corrected afterwards.

With `-o`, you also get `robots.csv`, `pairs.csv`, `scores.json` and two pictures for each run.

![When the robots found each other](docs/joining.png)

## Tried on slam_toolbox

[slam_toolbox](https://github.com/SteveMacenski/slam_toolbox) 2.10 has a mode where every robot
builds its own map and sends its scans to the others. bag2fleet, fleet-radio and fleet-score were
used to test it, with three robots in the bag2fleet demo building, on ROS 2 Lyrical.

![With one line changed, the robots no longer jump](docs/slam_toolbox_team.png)

Average error of the three robots in the last 10 s of each drive:

| | slam_toolbox 2.10.0 | with one line changed |
|---|---|---|
| correct starts, scans sent directly | 0.03 to 1.45 m, above 0.1 m in 10 of 12 drives | 0.03 to 0.05 m in all 12 |
| correct starts, through fleet-radio | 0.23 to 0.57 m | 0.04 m |
| starts wrong by 0.2 m and 2° | 0.35 to 1.33 m | 0.04 m |
| starts wrong by 0.5 m and 5° | 0.43 to 3.44 m | 0.03 m, once 0.98 m |
| starts wrong by 1 m and 10° | 1.49 m | 0.03 m, once 1.88 m |

When the robots send nothing, the error is 0.04 m with correct starts and 0.31 m with starts wrong
by 0.2 m and 2°.

**What goes wrong:** a robot's first scan is linked to the first scans of the other robots, even
when they show different places. At the first map correction, about 27 s in, these links pull the
robots off. [The changed line](examples/only_link_good_matches.py) only links scans that match.
Then sending scans does what it should: the robots find out for themselves that they were told a
wrong start. Not every time, as the table shows.

These are 4 to 12 drives per case with one simulated recording, and the robots start 18 to 27 m
apart. Robots that start side by side may not be affected. To repeat the test, start the
`slam_toolbox_team` workflow, or run
[examples/run_slam_toolbox_team.py](examples/run_slam_toolbox_team.py) on a computer with ROS 2.

## Part of a toolkit

Four tools that each work alone, and together let you test multi-robot SLAM with one robot's
recording:

1. [bag2fleet](https://github.com/imdsafi09/bag2fleet) splits the recording into several robots
   and writes down where they really were.
2. [fleet-radio](https://github.com/imdsafi09/fleet-radio) only lets messages through when the
   robots are in range, and writes `messages.csv`.
3. **fleet-score** tells you how well your SLAM did. It reads both directly:

```bash
fleet-score my_bag_fleet my_run
```

4. [bag2fault](https://github.com/imdsafi09/bag2fault) damages a recording on purpose, to find out which sensor faults break
   your SLAM.

## Options

| Option | Meaning | Default |
|---|---|---|
| `-o FOLDER` | save tables and pictures | only print |
| `--joined M` | robots count as joined once they agree this well | 1 m |
| `--meet M` | robots this close count as having been at the same place | 3 m |
| `--segment M` | measure drift over pieces of this length | 10 m |
| `--max-gap S` | longest gap to fill between two positions | 1 s |
| `--scale` | also fit the size of the map, for a single camera | off |

## Know the limits

- **It scores paths, not maps.** Two maps whose paths fit will normally fit too, but the walls
  themselves are never looked at.
- **Map offsets include a little of each robot's own error,** because the place of a map is worked
  out from its path. Differences smaller than the own errors mean nothing.
- **Both files must follow the same point of the robot.** If the truth follows the robot's centre
  and your SLAM the laser, the distance between them counts as error. A fixed turn, such as a
  camera frame, is noticed and allowed for.
- **The score is only as good as the truth.** Odometry is not truth, as it drifts.
- **A robot that only drives in a straight line** cannot show where its map lies, so that number is
  left out.

## How it is tested

Errors of a known size are put in on purpose and must come out again: a map shifted by 1 m, turned
by 3 degrees, joined after 23 s. Own and team errors are also compared with evo on random paths
and must be the same.

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
