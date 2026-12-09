#!/usr/bin/env bash
# Short form of tools/sim_calib/replay.py: feed a recorded real drive into the Unity car and compare speeds.
#
#   tools/sim_replay.sh                 list the drive segments of the recording
#   tools/sim_replay.sh 6               replay segment 6 with the steering held straight
#   tools/sim_replay.sh 6 --steering    replay the recorded steering too (needs open space in Unity)
#
# First start the simulation WITHOUT motor commands from vesc_bridge:  tools/sim_start.sh arm:=false
# Recording: SIM_REPLAY_SESSION (default: the first 11/25 drive). Results: log/sim_calib/.
CLEAN_WS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
SESSION=${SIM_REPLAY_SESSION:-$HOME/project/data_processed/20261125_134934_drive}
TOOL=$CLEAN_WS/tools/sim_calib/replay.py
if [ $# -eq 0 ]; then
  exec "$CLEAN_WS/run_clean.sh" sim exec python3 "$TOOL" "$SESSION" --list
fi
segment=$1
shift
exec "$CLEAN_WS/run_clean.sh" sim exec python3 "$TOOL" "$SESSION" --segment "$segment" "$@"
