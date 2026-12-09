#!/usr/bin/env bash
# Start the receiver that Unity connects to. Not a ROS process.
#
#   tools/sim_up.sh receiver   clean_sim/receiver (Socket.IO) on port 4566 and tools/unity_ack_proxy.py on port 4567,
#                              the port Unity connects to  (SIM_ACK_PROXY=0: the receiver itself on 4567)
#
# The simulated sensors (sim_joystick, sim_lidar, sim_oak) and unity_vesc are ROS nodes of clean_sim and are
# started by  ./run_clean.sh sim drivers unity_car_model:=true .  tools/sim_start.sh starts both.
# The receiver's Python packages are in clean_ws/pydeps_receiver (tools/install_pydeps.sh --receiver) and are
# put on the path for the receiver only.
set -uo pipefail
CLEAN_WS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
what=${1:-}
[ $# -gt 0 ] && shift
base_env=("HOME=$HOME" "PATH=/usr/local/bin:/usr/bin:/bin")
for v in USER LOGNAME TERM LANG; do [ -n "${!v:-}" ] && base_env+=("$v=${!v}"); done

case $what in
  receiver)
    deps=$CLEAN_WS/pydeps_receiver
    [ -d "$deps/socketio" ] || { echo "ERROR: $deps is missing: tools/install_pydeps.sh --receiver"; exit 1; }
    if pgrep -f 'clean_sim\.receiver|receiver\.py' >/dev/null; then
      echo "a receiver is already running:"; pgrep -af 'clean_sim\.receiver|receiver\.py'; exit 2
    fi
    port=${SIM_UNITY_PORT:-4567}
    run=(env -i "${base_env[@]}" "PYTHONPATH=$deps:$CLEAN_WS/src/clean_sim" /usr/bin/python3 -u -m clean_sim.receiver)
    if [ "${SIM_ACK_PROXY:-1}" != 1 ]; then
      echo "[sim_up] receiver on port $port (no ack proxy)"
      exec "${run[@]}" --port "$port" "$@"
    fi
    # Unity connects to $port = tools/unity_ack_proxy.py, which hands everything to the receiver on $inner.
    # Without it every telemetry message that carries a camera image arrives about 60 ms late (see the proxy).
    inner=$((port - 1))
    echo "[sim_up] receiver on port $inner, Unity side: unity_ack_proxy on port $port"
    "${run[@]}" --port "$inner" "$@" &
    receiver_pid=$!
    env -i "${base_env[@]}" /usr/bin/python3 -u "$CLEAN_WS/tools/unity_ack_proxy.py" "$port" "$inner" &
    proxy_pid=$!
    trap 'kill -INT "$receiver_pid" 2>/dev/null; kill "$proxy_pid" 2>/dev/null; wait' INT TERM EXIT
    wait "$receiver_pid" ;;
  *)
    sed -n '2,10p' "$0"; exit 1 ;;
esac
