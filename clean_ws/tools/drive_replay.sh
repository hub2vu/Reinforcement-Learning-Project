#!/usr/bin/env bash
# drive_core against a recorded teaching drive: the whole node in the real ROS graph, without Unity and without a car.
#
#   tools/drive_replay.sh <teaching drive folder> [model = profile yaml] [seconds = 60] [more drive.launch.py arguments]
#   e.g.  tools/drive_replay.sh ~/teach_runs/Data--FullLap_Empty/d000
#         tools/drive_replay.sh ~/teach_runs/Data--TrafficSignal/d016 resnet18__flip_color 18 record:=true
#
# The drive's camera pictures, scans, measured speeds and IMU are played back on their topics (a copy of the bag: the
# original is not opened), vesc_bridge runs not armed, drive_core decides. Nothing reacts to its commands (the
# recorded car drove the teacher's line), so this shows: does the node start, run on time and answer like the
# teacher - not: does it drive a lap. Results in log/drive_replay_<time>/ :
#   report.txt   commands against the teacher's decisions, tick times, late/stale ticks   (drive_replay_report.py)
#   watch.log    tools/drive_watch.py during the replay (also what the watch itself costs)
#   probe.log    tools/perf_probe.py: topic rates and CPU per process
#   drive.log, drivers.log, bag/
set -uo pipefail
CLEAN_WS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
cd "$CLEAN_WS" || exit 1
DRIVE=${1:-}
MODEL=${2:-}
SECONDS_TO_PLAY=${3:-60}
[ -d "$DRIVE/bag" ] || { sed -n '2,16p' "$0"; exit 1; }
OUT=$CLEAN_WS/log/drive_replay_$(date +%Y%m%d_%H%M%S)
COPY=$(mktemp -d /tmp/drive_replay.XXXXXX)
mkdir -p "$OUT"
cp "$DRIVE"/bag/* "$COPY"/ || exit 1
PIDS=()
stop_all() {
  pkill -INT -f "ros2 bag (play|record) .*($COPY|$OUT)" 2>/dev/null
  pkill -INT -f 'lib/clean_drive/drive_core|lib/clean_drivers/vesc_bridge|launch clean_bringup (drive|drivers)|tools/drive_watch.py' 2>/dev/null
  sleep 2
  rm -rf "$COPY"
}
trap stop_all EXIT

echo "[replay] vesc_bridge (not armed, no dead-man) and drive_core${MODEL:+, model $MODEL}"
setsid ./run_clean.sh sim drivers require_deadman:=false > "$OUT/drivers.log" 2>&1 &
sleep 2
CLEAN_FORCE=1 setsid ./run_clean.sh sim drive ${MODEL:+model:=$MODEL} "${@:4}" > "$OUT/drive.log" 2>&1 &
sleep 5
grep -q 'one step takes' "$OUT/drive.log" || { echo "[replay] drive_core did not start:"; tail -5 "$OUT/drive.log"; exit 1; }
CLEAN_FORCE=1 setsid ./run_clean.sh sim exec ros2 bag record -o "$OUT/bag" /ackermann_cmd /sim/teacher/decision /clean/drive/state \
    /clean/vesc/state > "$OUT/record.log" 2>&1 &
CLEAN_FORCE=1 setsid ./run_clean.sh sim watch --no-csv --seconds "$((SECONDS_TO_PLAY + 4))" > "$OUT/watch.log" 2>&1 &
sleep 2
echo "[replay] playing $DRIVE for $SECONDS_TO_PLAY s"
CLEAN_FORCE=1 setsid ./run_clean.sh sim exec ros2 bag play "$COPY" --topics /oak/rgb/image_raw/compressed /scan /sensors/core \
    /oak/imu/data /sim/teacher/decision > "$OUT/play.log" 2>&1 &
sleep 8
CLEAN_FORCE=1 ./run_clean.sh sim probe --duration 10 > "$OUT/probe.log" 2>&1
sleep "$((SECONDS_TO_PLAY > 20 ? SECONDS_TO_PLAY - 20 : 1))"
pkill -INT -f "ros2 bag play $COPY" 2>/dev/null
sleep 6                                   # the inputs stop: drive_core must go to STALE and send speed 0
pkill -INT -f "ros2 bag record -o $OUT/bag" 2>/dev/null
for _ in 1 2 3 4 5 6 7 8; do pgrep -f "ros2 bag record -o $OUT/bag" > /dev/null || break; sleep 0.5; done
stop_all
trap - EXIT
CLEAN_FORCE=1 ./run_clean.sh sim exec python3 tools/drive_replay_report.py "$OUT" 2>&1 | grep -v '^\[clean\]' | tee "$OUT/report.txt"
