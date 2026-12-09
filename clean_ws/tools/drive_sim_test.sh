#!/usr/bin/env bash
# One test drive of drive_core in the Unity simulation (closed loop), checked like a teaching drive.
#
#   tools/drive_sim_test.sh [model = profile yaml] [seconds = 70] [top speed m/s = 1.1] [parameters of drive_core ...]
#   e.g.  tools/drive_sim_test.sh
#         tools/drive_sim_test.sh resnet18__flip_color 70
#         tools/drive_sim_test.sh p_core_no_distill 100 0.5 -p 'scan_ignore_deg:=[-61.0,-46.0,45.0,59.0]'    # as on the car
#
# Before: Unity playing with Connect pressed and autonomous on (as for tools/teach/teach_drive.sh).
# What it does (the steps of the model test drives, ~/model_test/run.sh, with drive_core as the driver):
#   1. starts the simulation with motor commands, without dead-man, speeds up to [top speed] - unless it already runs that way
#   2. puts car and scene back to the start and has Unity write its map again        (tools/teach/unity_setting.py)
#   3. records commands, ground truth and states; drive_core drives for [seconds]
#   4. checks the drive against the map (tools/teach/check_drive.py), and by the six questions of ~/model_test/score6.py if that is there
# Everything of the drive is in log/drive_sim_<time>/ (check.log, check.png, six.txt, drive.log, watch.log, bag/).
# The simulation keeps running afterwards (stop it with tools/sim_start.sh stop).
exec 2>&1
set -uo pipefail
CLEAN_WS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
cd "$CLEAN_WS" || exit 1
case ${1:-} in -h|--help) sed -n '2,17p' "$0"; exit 0 ;; esac
MODEL=${1:-}
SECONDS_TO_DRIVE=${2:-70}
TOP_SPEED=${3:-1.1}
EXTRA=("${@:4}")
TOPICS=(/ackermann_cmd /sim/truth /sensors/core /clean/vesc/state /clean/drive/state /commands/motor/duty_cycle /commands/servo/position)
OUT=$CLEAN_WS/log/drive_sim_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT" || exit 1
echo "model=${MODEL:-profile yaml} seconds=$SECONDS_TO_DRIVE top_speed=$TOP_SPEED extra=${EXTRA[*]:-}" > "$OUT/arguments.txt"
TRUTH_STARTED=0

stop_drive() {
  pkill -INT -f 'lib/clean_drive/drive_core' 2>/dev/null
  pkill -INT -f "ros2 bag record -o $OUT/bag" 2>/dev/null
  pkill -INT -f 'tools/drive_watch.py' 2>/dev/null
  [ "$TRUTH_STARTED" = 1 ] && pkill -INT -f 'lib/clean_sim/sim_truth' 2>/dev/null
  for _ in 1 2 3 4 5 6 7 8; do pgrep -f "ros2 bag record -o $OUT/bag" > /dev/null || break; sleep 0.5; done
}
trap stop_drive EXIT

frames() { curl -s -m 2 http://127.0.0.1:4567/health | grep -oE '"received_frames": *[0-9]+' | grep -oE '[0-9]+$'; }
unity_sends() { local a b; a=$(frames); sleep 1; b=$(frames); [ -n "$a" ] && [ -n "$b" ] && [ "$b" -gt "$a" ]; }
drivers_up() { pgrep -af 'launch clean_bringup drivers' | grep 'require_deadman:=false' | grep -q "max_speed_mps:=$TOP_SPEED\( \|$\)"; }

if ! drivers_up; then
  echo "[drive_sim] starting the simulation with motor commands, without dead-man, speeds up to $TOP_SPEED m/s"
  tools/sim_start.sh stop > /dev/null 2>&1
  setsid tools/sim_start.sh arm:=true require_deadman:=false "max_speed_mps:=$TOP_SPEED" > "$OUT/sim_start.log" 2>&1 &
  for _ in $(seq 1 45); do drivers_up && unity_sends && break; sleep 1; done
  sleep 3
fi
sending=0
for _ in $(seq 1 20); do unity_sends && { sending=1; break; }; done
[ "$sending" = 1 ] || { echo "[drive_sim] Unity sends nothing (Play, Connect, autonomous); simulation log: $OUT/sim_start.log or $CLEAN_WS/log/sim_start"; exit 1; }

python3 tools/teach/unity_setting.py car_restart=$(( $(date +%s) % 1000000 )) > /dev/null || exit 1
sleep 4
python3 tools/teach/unity_setting.py fresh_map > /dev/null || { echo "[drive_sim] no fresh map from Unity: not driving, the check would use an old one"; exit 1; }

if ! pgrep -f 'lib/clean_sim/sim_truth' > /dev/null; then
  TRUTH_STARTED=1
  CLEAN_FORCE=1 setsid ./run_clean.sh sim exec install/clean_sim/lib/clean_sim/sim_truth --ros-args -r __node:=sim_truth \
      --params-file src/clean_bringup/config/sim.yaml > "$OUT/sim_truth.log" 2>&1 &
fi
CLEAN_FORCE=1 setsid ./run_clean.sh sim exec ros2 bag record -o "$OUT/bag" "${TOPICS[@]}" > "$OUT/record.log" 2>&1 &
sleep 2

echo "[drive_sim] drive_core${MODEL:+ ($MODEL)} drives for $SECONDS_TO_DRIVE s, top speed $TOP_SPEED${EXTRA:+, ${EXTRA[*]}} -> $OUT"
CLEAN_FORCE=1 setsid ./run_clean.sh sim exec install/clean_drive/lib/clean_drive/drive_core --ros-args -r __node:=drive_core --disable-external-lib-logs \
    --params-file install/clean_bringup/share/clean_bringup/config/sim.yaml -p "models_dir:=$CLEAN_WS/models" ${MODEL:+-p "model:=$MODEL"} "${EXTRA[@]}" > "$OUT/drive.log" 2>&1 &
CLEAN_FORCE=1 setsid ./run_clean.sh sim watch --no-csv > "$OUT/watch.log" 2>&1 &
started=0
for _ in $(seq 1 40); do grep -q -- '-> DRIVE' "$OUT/drive.log" && { started=1; break; }; sleep 0.5; done
[ "$started" = 1 ] || { echo "[drive_sim] drive_core did not start driving:"; grep -v '^\[clean\]' "$OUT/drive.log" | tail -5; exit 1; }
sleep "$SECONDS_TO_DRIVE"
stop_drive
trap - EXIT
sed 's/\x1b\[[0-9;]*m//g' "$OUT/drive.log" | grep -E '\[drive_core\]: ' | sed 's/.*\[drive_core\]: /[drive_sim]   /' | grep -E "one step|scan:|late|STALE|FAULT" | tail -4 | cut -c1-210
CLEAN_FORCE=1 ./run_clean.sh sim exec python3 tools/teach/check_drive.py "$OUT" --asked "$SECONDS_TO_DRIVE" > "$OUT/check.log" 2>&1
grep -v '^\[clean\]' "$OUT/check.log" | grep -E "DRIVE OK|PROBLEMS" | cut -c1-400
if [ -f "$HOME/model_test/score6.py" ]; then
  CLEAN_FORCE=1 ./run_clean.sh sim exec python3 - "$OUT" > "$OUT/six.txt" 2>&1 <<'PY'
import os, sys
sys.path.insert(0, os.path.expanduser('~/model_test'))
import score6
s = score6.score(sys.argv[1], score6.Course((os.environ.get('CLEAN_UNITY_PROJECT') or '/sim/AutoDRIVE') + '/Logs/sim_map.json'))
if s is None:
    print('six questions: no ground truth in the bag')
else:
    lap = f'lap {s["lap_s"]} s' if s['lap_done'] else f'NO LAP (progress {s["lap_progress"]})' + (' LEFT THE COURSE at ' + str(s['off_course_at_s']) + ' s' if s['off_course'] else '')
    print(f'six questions: red light wheel on line {s["red_wheel_on_line"]}/{s["red_phases"]} | zigzag cones touched {s["zigzag_cones_touched"]} (nearest {s["zigzag_gap_min_cm"]} cm) | '
          f'corridor cones touched {s["corridor_cones_touched"]} (nearest {s["corridor_gap_min_cm"]} cm) | tunnel touched {s["tunnel_touched"]} ({s["tunnel_gap_min_cm"]} cm) | '
          f'white line {s["line_times"]}x {s["line_seconds"]} s | {lap} | collisions {s["collisions"]} | mean speed {s["mean_speed_mps"]} m/s')
PY
  grep -h "six questions" "$OUT/six.txt" | sed 's/^/[drive_sim] /'
fi
echo "[drive_sim] folder: $OUT"
