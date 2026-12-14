"""Run slam_toolbox's multi-robot mode on a bag2fleet recording, and save what each robot believed.

    python3 examples/run_slam_toolbox_team.py demo/office_fleet results/together
    python3 examples/run_slam_toolbox_team.py demo/office_fleet results/radio --radio radio.yaml
    python3 examples/run_slam_toolbox_team.py demo/office_fleet results/alone --alone

Needs slam_toolbox 2.10 or newer, which comes with ROS 2 Lyrical, and a recording split with
`bag2fleet ... --separate-tf`. Then score the results with fleet-score.

Every robot runs its own slam_toolbox with its own map, and they send each other their scans.
With --radio the scans go through fleet-radio, whose settings must share `localized_scan`. With
--alone nothing is sent.

This SLAM has to be told where each robot starts. It gets the right answer from fleet.json, unless
you ask for a wrong one: `--start-error 1 10` puts every robot except the first 1 m away from its
true start, turned by 10 degrees.

The path is the robot's live belief: at each odometry message, the newest correction from its
slam_toolbox with that odometry on top. Later corrections do not change what was written.
"""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from tf2_msgs.msg import TFMessage

SHARED = "localized_scan"
SILENT = 3.0  # seconds without slam_toolbox after which it counts as gone


# A pose is (x, y, heading).

def join(a, b):
    """Pose b, given as seen from a, in the frame that a is given in."""
    cos, sin = math.cos(a[2]), math.sin(a[2])
    return a[0] + cos * b[0] - sin * b[1], a[1] + sin * b[0] + cos * b[1], a[2] + b[2]


def flat(position, q):
    return position.x, position.y, 2 * math.atan2(q.z, q.w)


def starts(fleet, metres=0.0, degrees=0.0):
    """{robot: where it is told it starts}. The first robot is always told the truth."""
    out = {}
    for i, robot in enumerate(json.loads((fleet / "fleet.json").read_text())["robots"]):
        place = robot["start_in_shared_frame"]
        x, y, _ = place["position"]
        _, _, z, w = place["quaternion_xyzw"]
        yaw = 2 * math.atan2(z, w)
        if i:  # a different direction for every robot, but the same in every run
            way = math.radians(45 + 120 * i)
            x, y = x + metres * math.cos(way), y + metres * math.sin(way)
            yaw += math.radians(degrees) * (1 if i % 2 else -1)
        out[robot["name"]] = x, y, yaw
    return out


def settings(text, changes):
    """slam_toolbox's own multi-robot settings, with only these changed."""
    for name, value in changes.items():
        text, count = re.subn(rf"(?m)^([ ]+{name}:[ ]*)[^#\s]+", rf"\g<1>{value}", text)
        if count == 0:  # a setting that the file leaves at its default
            text, count = re.subn(r"(?m)^([ ]*)ros__parameters:[ ]*$",
                                  rf"\g<0>\n\g<1>  {name}: {value}", text)
        if count != 1:
            raise SystemExit(f"I cannot change {name} in the settings of slam_toolbox.")
    return text


class Robot:
    """Tells one slam_toolbox where the robot starts, and writes down what it believes."""

    def __init__(self, node, name, start, file):
        self.name, self.start, self.file = name, start, file
        self.correction, self.heard = None, 0.0
        self.lines = self.odometry = 0
        self.used = {}  # robot -> how many of its scans went into this robot's map
        node.create_subscription(TFMessage, f"/{name}/tf", self.on_tf, 1000)
        node.create_subscription(Odometry, f"/{name}/odom", self.on_odometry, 1000)
        self.static = node.create_publisher(
            TFMessage, f"/{name}/tf_static",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        edge = TransformStamped()
        edge.header.frame_id, edge.child_frame_id = "global_odom", "odom"
        edge.transform.translation.x, edge.transform.translation.y = start[0], start[1]
        edge.transform.rotation.z = math.sin(start[2] / 2)
        edge.transform.rotation.w = math.cos(start[2] / 2)
        self.static.publish(TFMessage(transforms=[edge]))

    def on_tf(self, msg):
        for item in msg.transforms:
            if item.header.frame_id != "map":
                continue
            if item.child_frame_id == "global_odom":
                self.correction = flat(item.transform.translation, item.transform.rotation)
                self.heard = time.monotonic()
            elif "/" in item.child_frame_id:  # it has just placed another robot's scan
                other = item.child_frame_id.split("/")[0]
                self.used[other] = self.used.get(other, 0) + 1

    def on_odometry(self, msg):
        self.odometry += 1
        if self.correction is None or time.monotonic() - self.heard > SILENT:
            return
        pose = flat(msg.pose.pose.position, msg.pose.pose.orientation)
        x, y, yaw = join(join(self.correction, self.start), pose)
        stamp = msg.header.stamp
        self.file.write(f"{stamp.sec}.{stamp.nanosec:09d} {x:.6f} {y:.6f} 0 0 0 "
                        f"{math.sin(yaw / 2):.9f} {math.cos(yaw / 2):.9f}\n")
        self.lines += 1


class Gateway:
    """Puts the radio between one robot's slam_toolbox and the others.

    slam_toolbox sends and receives on the same topic. This takes out the robot's own scans for
    the radio to send, and puts in the ones that the radio delivers.
    """

    def __init__(self, node, name, others):
        from slam_toolbox.msg import LocalizedLaserScan as Scan
        self.name, self.sent, self.received = name, 0, 0
        self.out = node.create_publisher(Scan, f"/{name}/{SHARED}", 100)
        self.back = node.create_publisher(Scan, f"/{name}/shared_scans", 100)
        node.create_subscription(Scan, f"/{name}/shared_scans", self.on_shared, 100)
        for other in others:
            node.create_subscription(Scan, f"/{name}/radio/{other}/{SHARED}", self.on_radio, 100)

    def on_shared(self, scan):
        if scan.scan.header.frame_id.split("/")[0] == self.name:
            self.sent += 1
            self.out.publish(scan)

    def on_radio(self, scan):
        self.received += 1
        self.back.publish(scan)


def start(command, log):
    return subprocess.Popen([str(c) for c in command], stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)


def stop(process):
    if process.poll() is None:
        os.kill(process.pid, signal.SIGINT)  # `ros2` passes it on to the programs it started
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def start_clock(node, fleet):
    """Give everyone the time before the first scan, so that no message comes before the clock."""
    now = json.loads((fleet / "fleet.json").read_text())["start_ns"]
    clock = node.create_publisher(Clock, "/clock", 10)
    msg = Clock()
    msg.clock.sec, msg.clock.nanosec = now // 10**9, now % 10**9
    end = time.monotonic() + 2
    while time.monotonic() < end:
        clock.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_publisher(clock)


def share_topic(robot, args):
    if args.alone:
        return f"/{robot}/nobody_listens"
    return f"/{robot}/shared_scans" if args.radio else f"/{SHARED}"


def run(args, places):
    live = args.results / "live"
    live.mkdir(parents=True)
    config = Path(get_package_share_directory("slam_toolbox"), "config",
                  "mapper_params_online_multi_async.yaml")
    if not config.is_file():
        raise SystemExit("This slam_toolbox has no multi-robot mode. It needs 2.10 or newer.")
    node = rclpy.create_node("team_recorder")
    processes, logs, files = {}, [], []

    def launch(name, command):
        logs.append(open(args.results / f"{name}.log", "w"))
        processes[name] = start(command, logs[-1])

    def wait_until(ready, what):
        deadline = time.monotonic() + 60
        while not ready():
            for name, process in processes.items():
                if process.poll() is not None:
                    raise SystemExit(f"{name} stopped. See {args.results / name}.log.")
            if time.monotonic() > deadline:
                raise SystemExit(f"{what} did not start. See the .log files in {args.results}.")
            rclpy.spin_once(node, timeout_sec=0.2)

    try:
        robots, gateways = [], []
        for name, place in places.items():
            files.append(open(live / f"{name}.tum", "w"))
            robots.append(Robot(node, name, place, files[-1]))
            if args.radio:
                gateways.append(Gateway(node, name, [n for n in places if n != name]))
        with tempfile.TemporaryDirectory() as folder:
            for name in places:
                changed = Path(folder) / f"{name}.yaml"
                changed.write_text(settings(config.read_text(), {
                    "base_frame": "base_link", "scan_share_topic": share_topic(name, args),
                    **dict(item.split("=", 1) for item in args.set)}))
                launch(f"slam_toolbox_{name}", [
                    "ros2", "launch", "slam_toolbox",
                    "online_async_decentralized_multirobot_launch.py", f"namespace:={name}",
                    "use_sim_time:=true", f"slam_params_file:={changed}"])
            if args.radio:
                launch("radio", ["ros2", "run", "fleet_radio", "relay", args.radio,
                                 "--ros-args", "-p", "use_sim_time:=true"])
                wait_until(lambda: all(node.count_subscribers(f"/{n}/{SHARED}") for n in places),
                           "fleet-radio")
            wait_until(lambda: all(node.count_subscribers(f"/{n}/scan") for n in places),
                       "slam_toolbox")
            start_clock(node, args.fleet)
            launch("player", ["ros2", "bag", "play", args.fleet / "fleet", "--clock", "100"])
            player = processes["player"]
            while player.poll() is None:
                rclpy.spin_once(node, timeout_sec=0.1)
            end = time.monotonic() + 1
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.1)
        gone = [n for n, p in processes.items() if n != "player" and p.poll() is not None]
        print(f"{args.results.name}:")
        for robot in robots:
            used = ", ".join(f"{n} from {o}" for o, n in sorted(robot.used.items())) or "none"
            print(f"  {robot.name}: {robot.lines} of {robot.odometry} positions, "
                  f"scans used from others: {used}")
        for gateway in gateways:
            print(f"  {gateway.name}: gave the radio {gateway.sent} scans, "
                  f"got {gateway.received}")
        if gateways and not any(g.received for g in gateways):
            raise SystemExit(f"The radio delivered nothing. See {args.results / 'radio.log'}.")
        if gone:
            raise SystemExit(f"Stopped on the way: {', '.join(gone)}.")
        if player.returncode != 0 or not all(r.odometry for r in robots):
            raise SystemExit(f"The bag did not play properly. See {args.results / 'player.log'}. "
                             "Was it split with --separate-tf?")
    finally:
        for process in reversed(list(processes.values())):
            stop(process)
        for file in files + logs:
            file.close()
        node.destroy_node()
    for name in places:  # the live belief is also the result, as nothing is corrected afterwards
        (args.results / f"{name}.tum").write_text((live / f"{name}.tum").read_text())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fleet", type=Path, help="folder made by bag2fleet --separate-tf")
    parser.add_argument("results", type=Path, help="new folder for the result")
    how = parser.add_mutually_exclusive_group()
    how.add_argument("--radio", type=Path, metavar="FILE", help="send scans through fleet-radio")
    how.add_argument("--alone", action="store_true", help="send nothing")
    parser.add_argument("--start-error", type=float, nargs=2, default=(0, 0),
                        metavar=("METRES", "DEGREES"), help="tell the robots a wrong start")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="change a setting of slam_toolbox")
    args = parser.parse_args()
    if not (args.fleet / "fleet.json").is_file():
        sys.exit(f"{args.fleet} has no fleet.json. Make it with bag2fleet --separate-tf.")
    if args.results.exists():
        sys.exit(f"{args.results} already exists.")
    if any("=" not in item for item in args.set):
        sys.exit("--set needs NAME=VALUE.")
    places = starts(args.fleet, *args.start_error)
    rclpy.init()
    try:
        run(args, places)
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
