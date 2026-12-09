#!/usr/bin/env bash
# One driving session on the car with everything recorded, started and stopped from any shell (also over ssh).
#
#   tools/drive_session.sh start [arguments of all.launch.py]     e.g.  start arm:=true max_speed_mps:=0.5
#   tools/drive_session.sh status                                 mode, last lines of the watch
#   tools/drive_session.sh stop                                   stops the nodes, then prints what was kept
#
# start: the four drivers + drive_core (./run_clean.sh car all ... record:=true), and next to them
#   bag/        /ackermann_cmd, /clean/drive/state, /clean/vesc/state, /sensors/core, /commands/* (duty, servo), /joy, /estop
#   record      what the model saw and answered: pictures, scans, speed (drive_core/record.py; its folder is named in all.log)
#   watch.csv   one line a second: ticks, input ages, CPU of every node, temperature, battery   (watch.log: the same as text)
#   all.log     the output of all nodes
# all in log/session_<time>/. The nodes keep running after `start` returns; the car moves only while the dead-man is held.
# stop: SIGINT to the nodes (vesc_bridge sends duty 0 / servo centre as it leaves), then the launch.
set -uo pipefail
CLEAN_WS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
cd "$CLEAN_WS" || exit 1
PROFILE=car
CURRENT=$CLEAN_WS/log/session_current
NODES='lib/sllidar_ros2/sllidar_node|lib/vesc_driver/vesc_driver_node|lib/joy/joy_node|lib/clean_drivers/vesc_bridge|lib/clean_drive/drive_core'
TOPICS=(/ackermann_cmd /clean/drive/state /clean/vesc/state /sensors/core /commands/motor/duty_cycle /commands/servo/position /joy /estop)
running() { pgrep -f "$NODES" > /dev/null; }
field() { ./run_clean.sh $PROFILE exec ros2 topic echo --once "$1" 2>/dev/null | grep -E "^($2):" | tr '\n' ' '; }

case ${1:-} in
  start)
    shift
    running && { echo "[session] nodes are already running: tools/drive_session.sh stop"; exit 2; }
    OUT=$CLEAN_WS/log/session_$(date +%Y%m%d_%H%M%S)
    mkdir -p "$OUT" && echo "$OUT" > "$CURRENT"
    ./run_clean.sh $PROFILE check > "$OUT/check.log" 2>&1 || { echo "[session] the check blocks:"; grep -E "BLOCK" "$OUT/check.log"; exit 1; }
    grep -E "warn" "$OUT/check.log" | sed 's/^\[clean\] */[session] check: /'
    echo "$*" > "$OUT/arguments.txt"
    setsid nohup ./run_clean.sh $PROFILE all record:=true "$@" > "$OUT/all.log" 2>&1 < /dev/null &
    for _ in $(seq 1 90); do
      pgrep -f lib/clean_drivers/vesc_bridge > /dev/null && grep -q -E "STARTING -> |Traceback|process has died" "$OUT/all.log" 2>/dev/null && break
      sleep 1
    done
    if ! pgrep -f lib/clean_drivers/vesc_bridge > /dev/null || ! pgrep -f lib/clean_drive/drive_core > /dev/null \
       || grep -q -E "Traceback|process has died" "$OUT/all.log"; then
      echo "[session] NOT STARTED - the end of $OUT/all.log:"
      sed 's/\x1b\[[0-9;]*m//g' "$OUT/all.log" | grep -E "BLOCK|already running|blocking|Error|error|died|Traceback" | cut -c1-200 | tail -8
      pkill -INT -f "$NODES" 2>/dev/null; sleep 2; pkill -TERM -f 'ros2 launch clean_bringup' 2>/dev/null
      exit 1
    fi
    setsid nohup ./run_clean.sh $PROFILE exec ros2 bag record -o "$OUT/bag" "${TOPICS[@]}" > "$OUT/record_bag.log" 2>&1 < /dev/null &
    setsid nohup ./run_clean.sh $PROFILE watch --csv-file "$OUT/watch.csv" > "$OUT/watch.log" 2>&1 < /dev/null &
    sleep 4
    echo "[session] folder: $OUT"
    sed 's/\x1b\[[0-9;]*m//g' "$OUT/all.log" | grep -E "\[clean\] drivers|\[clean\] drive |ARMED|not armed|model .* one step|camera: |scan: |recording every|max_speed|vesc_bridge [0-9]" \
      | sed -E 's/^\[[a-z_]+-[0-9]+\] *//; s/^\[(INFO|WARN|ERROR)\] \[[0-9.]+\] //' | cut -c1-210
    echo "[session] joystick: $(ls /dev/input/js* 2>/dev/null | tr '\n' ' ' || true)$(ls /dev/input/js* > /dev/null 2>&1 || echo 'NONE - the dead-man cannot be pressed')"
    echo "[session] vesc_bridge: $(field /clean/vesc/state 'state|reason|armed|deadman_ok')"
    echo "[session] drive_core:  $(field /clean/drive/state 'mode|reason|tick_ms_median|camera_fps')"
    ;;
  status)
    [ -f "$CURRENT" ] || { echo "[session] no session yet"; exit 1; }
    OUT=$(cat "$CURRENT")
    running && echo "[session] running, folder $OUT" || echo "[session] NOT running (last folder $OUT)"
    grep -v '^\[clean\]' "$OUT/watch.log" 2>/dev/null | tail -${2:-4} | cut -c1-360
    ;;
  stop)
    [ -f "$CURRENT" ] || { echo "[session] no session yet"; exit 1; }
    OUT=$(cat "$CURRENT")
    pkill -INT -f 'tools/drive_watch.py' 2>/dev/null
    pkill -INT -f "$NODES" 2>/dev/null
    for _ in $(seq 1 20); do running || break; sleep 0.5; done
    pkill -INT -f "ros2 bag record -o $OUT/bag" 2>/dev/null
    for _ in $(seq 1 16); do pgrep -f "ros2 bag record -o $OUT/bag" > /dev/null || break; sleep 0.5; done
    pkill -TERM -f 'ros2 launch clean_bringup' 2>/dev/null; sleep 1
    pkill -TERM -f "$NODES|ros2 bag record -o $OUT/bag|tools/drive_watch.py" 2>/dev/null
    sleep 1; pkill -KILL -f 'tools/drive_watch.py' 2>/dev/null       # a watch of an older version did not end on a signal
    pkill -TERM -f 'ros2-daemon --ros-domain-id 42' 2>/dev/null
    left=$(ps -eo pid,args | grep -E "$NODES|ros2 launch clean_bringup|ros2 bag record|tools/drive_watch.py" | grep -v grep)
    [ -z "$left" ] && echo "[session] stopped: nothing of clean_ws is running" || { echo "[session] STILL RUNNING:"; echo "$left" | cut -c1-150; }
    record=$(sed 's/\x1b\[[0-9;]*m//g' "$OUT/all.log" | grep -oE "recording every model step to [^ ]+" | tail -1 | awk '{print $NF}')
    [ -n "$record" ] && echo "$record" > "$OUT/record_folder.txt"
    echo "[session] folder: $OUT   (pictures and scans the model saw: ${record:-none})"
    du -sh "$OUT" ${record:+"$record"} 2>/dev/null | sed 's/^/[session]   /'
    ;;
  *)
    sed -n '2,15p' "$0"; exit 1 ;;
esac
