#!/usr/bin/env bash
# One teaching drive in the Unity simulation: the teacher drives, everything is recorded, the drive is checked and
# turned into training samples.
#
#   tools/teach/teach_drive.sh [seconds = 70] [name = drive_<date>_<time>] [teach.launch.py arguments]
#   e.g.  tools/teach/teach_drive.sh 70 lap_a push_cm:=12 push_seed:=3     (now and then the car is sent up to 12 cm beside the line)
#
# Before: Unity playing with Connect pressed and autonomous on. Unity's real_car.json needs truth_port 4568 and
# bev_port 4569 (the view from above, recorded as ground truth).
# What it does:
#   1. starts the simulation with motor commands, without dead-man and with speeds up to 1.1 m/s
#      (tools/sim_start.sh arm:=true require_deadman:=false max_speed_mps:=1.1) unless it already runs that way
#   2. puts the car and the scene back to the start (tools/teach/unity_setting.py car_restart=...) and has Unity
#      write its map again (unity_setting.py fresh_map): the scene as it is now, also when cones were moved while playing
#   3. starts sim_truth + sim_bev + teacher and records for [seconds]:  ~/teach_runs/<name>/bag
#   4. checks the drive (tools/teach/check_drive.py)          ~/teach_runs/<name>/check.json, check.png
#   5. makes the training samples (tools/teach/make_samples.py)   $TEACH_OUT/<name>/   (default /sim/DATA/train_sim)
# The simulation keeps running afterwards (stop it with tools/sim_start.sh stop).
set -uo pipefail
CLEAN_WS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)
cd "$CLEAN_WS" || exit 1
SECONDS_TO_DRIVE=${1:-70}
NAME=${2:-drive_$(date +%Y%m%d_%H%M%S)}
RUNS=${TEACH_RUNS:-$HOME/teach_runs}
OUT=${TEACH_OUT:-/sim/DATA/train_sim}
LAUNCH_ARGS=("${@:3}")
DRIVE=$RUNS/$NAME
TOP_SPEED=1.1      # [m/s] vesc_bridge passes speeds up to this (= max_speed_mps of car.yaml and sim.yaml); the teacher's lane speed goes up to 1.1
TOPICS=(/sim/teacher/decision /ackermann_cmd /oak/rgb/image_raw/compressed /scan /sim/truth /sim/bev/compressed /sensors/core
        /commands/motor/duty_cycle /commands/servo/position /oak/imu/data /clean/vesc/state)
mkdir -p "$DRIVE" || exit 1

stop_teaching() { pkill -INT -f 'ros2 bag record|teach\.launch\.py' 2>/dev/null; sleep 1; pkill -INT -f 'lib/clean_sim/(sim_truth|sim_bev|teacher)' 2>/dev/null; }
trap stop_teaching EXIT
stop_teaching

# Unity's sensor frames arrive at the bridge (a connection alone is not enough: it can be open and silent)
frames() { curl -s -m 2 http://127.0.0.1:4567/health | grep -oE '"received_frames": *[0-9]+' | grep -oE '[0-9]+$'; }
unity_sends() { local a b; a=$(frames); sleep 1; b=$(frames); [ -n "$a" ] && [ -n "$b" ] && [ "$b" -gt "$a" ]; }

drivers_up() { pgrep -af 'launch clean_bringup drivers' | grep 'require_deadman:=false' | grep -q "max_speed_mps:=$TOP_SPEED"; }
if ! drivers_up; then
  echo "[teach] starting the simulation with motor commands, without dead-man, speeds up to $TOP_SPEED m/s"
  tools/sim_start.sh stop > /dev/null 2>&1
  setsid tools/sim_start.sh arm:=true require_deadman:=false "max_speed_mps:=$TOP_SPEED" > "$DRIVE/sim_start.log" 2>&1 &
  for _ in $(seq 1 45); do drivers_up && unity_sends && break; sleep 1; done
  sleep 3
fi
sending=0                                          # Unity now and then stands still for some seconds: wait up to 30 s for it
for _ in $(seq 1 20); do unity_sends && { sending=1; break; }; done
[ "$sending" = 1 ] || { echo "[teach] Unity sends nothing (Play, Connect, autonomous); simulation log: $DRIVE/sim_start.log"; exit 1; }

# car and scene back to the start: any other number makes Unity do it
python3 tools/teach/unity_setting.py car_restart=$(( $(date +%s) % 1000000 )) > /dev/null || exit 1
sleep 4
# the map as the scene is now: the teacher's line and the check are made from it (cones may have been moved while Unity plays)
python3 tools/teach/unity_setting.py fresh_map > /dev/null || { echo "[teach] no fresh map from Unity: not driving with an old one"; exit 1; }

echo "[teach] driving for $SECONDS_TO_DRIVE s -> $DRIVE"
CLEAN_FORCE=1 setsid ./run_clean.sh sim exec ros2 bag record -o "$DRIVE/bag" "${TOPICS[@]}" > "$DRIVE/record.log" 2>&1 &
sleep 2
CLEAN_FORCE=1 setsid ./run_clean.sh sim exec ros2 launch clean_bringup teach.launch.py "${LAUNCH_ARGS[@]}" > "$DRIVE/teach.log" 2>&1 &
sleep "$SECONDS_TO_DRIVE"
stop_teaching
for _ in 1 2 3 4 5 6; do pgrep -f 'ros2 bag record' > /dev/null || break; sleep 0.5; done
trap - EXIT

# TEACH_LANE_EDGE_M (set by teach_many.py --cone-entry): how far the body's corners may be from the lane middle in this drive
CLEAN_FORCE=1 ./run_clean.sh sim exec python3 tools/teach/check_drive.py "$DRIVE" --asked "$SECONDS_TO_DRIVE" \
  ${TEACH_LANE_EDGE_M:+--lane-edge "$TEACH_LANE_EDGE_M"} 2>&1 | grep -v '^\[clean\]'
passed=${PIPESTATUS[0]}
if [ "$passed" = 0 ]; then
  CLEAN_FORCE=1 ./run_clean.sh sim exec python3 tools/teach/make_samples.py "$DRIVE" "$OUT/$NAME" 2>&1 | grep -v '^\[clean\]'
else
  echo "[teach] the drive did not pass the check: no samples made (picture: $DRIVE/check.png)"
fi
exit "$passed"
