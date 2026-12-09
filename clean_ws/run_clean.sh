#!/usr/bin/env bash
# clean_ws isolated runner (docs/ARCHITECTURE.md 5.1).
#
#   ./run_clean.sh <car|sim> <target> [launch args / options]
#     check     environment isolation + running ROS processes + devices; exit 2 if something blocks
#     drivers   drivers.launch.py  car: sllidar + vesc_driver + joy_node + vesc_bridge | sim: vesc_bridge
#               (arm:=false by default: no /commands/* publishers)
#     camera    camera_test.launch.py (camera_node; car opens the OAK, sim decodes the sim_oak JPEG)
#     drive     drive.launch.py: drive_core, a trained model drives   [model:=<folder under models/>]
#     all       drivers + drive in one launch   [arm:=true max_speed_mps:=0.5 model:=<name>]
#     estop     keyboard E-Stop in this terminal (SPACE = stop, r = release request)
#     bench     tools/drive_bench.py: can this computer run the model? time per decision, CPU, answers   [--model <name>]
#     watch     tools/drive_watch.py: what to look at while driving, one line a second (+ its own CPU cost)
#     probe     tools/perf_probe.py: topic rates + per-process CPU   [--duration 10]
#     selftest  tools/bridge_selftest.py: vesc_bridge end-to-end on a private test domain (no hardware)
#     test      pytest of the pure-Python units (no ROS graph)
#     shell     interactive shell with exactly this environment (ros2 topic hz ..., htop)
#     exec      run one command in this environment: ./run_clean.sh car exec ros2 topic hz /scan
#   e.g.  ./run_clean.sh sim check      ./run_clean.sh car drivers max_speed_mps:=0.5      ./run_clean.sh car shell
#
# The script restarts itself under `env -i` (only HOME USER LOGNAME TERM LANG DISPLAY XAUTHORITY kept), sources
# /opt/ros/humble and ~/clean_ws/install only (+ clean_ws/pydeps: ONNX Runtime, tools/install_pydeps.sh),
# and sets ROS_DOMAIN_ID=42, ROS_LOCALHOST_ONLY=1.
# Knobs: CLEAN_DOMAIN_ID, CLEAN_LOCALHOST_ONLY, CLEAN_RMW, CLEAN_FORCE=1 (start despite blocking processes),
#        CLEAN_UNITY_PROJECT (sim: the Unity project whose real_car.json and Logs/sim_map.json are used; default /sim/AutoDRIVE).
set -uo pipefail
CLEAN_WS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)

if [ "${CLEAN_ISOLATED:-}" != 1 ]; then
  keep=("HOME=$HOME" CLEAN_ISOLATED=1)
  for v in USER LOGNAME TERM LANG LC_ALL DISPLAY XAUTHORITY CLEAN_DOMAIN_ID CLEAN_LOCALHOST_ONLY CLEAN_RMW \
           CLEAN_FORCE CLEAN_ROS_DIR CLEAN_UNITY_PROJECT; do
    [ -n "${!v:-}" ] && keep+=("$v=${!v}")
  done
  path=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
  [ -d /usr/local/cuda/bin ] && path=/usr/local/cuda/bin:$path
  exec env -i "${keep[@]}" "PATH=$path" /bin/bash --noprofile --norc "$CLEAN_WS/run_clean.sh" "$@"
fi

usage() { sed -n '2,24p' "$CLEAN_WS/run_clean.sh"; exit 1; }
[ $# -ge 2 ] || usage
profile=$1 target=$2
shift 2
case $profile in car|sim) ;; *) usage ;; esac

ROS_DIR=${CLEAN_ROS_DIR:-/opt/ros/humble}
[ -f "$ROS_DIR/setup.bash" ] || { echo "ERROR: $ROS_DIR/setup.bash not found (CLEAN_ROS_DIR=...)"; exit 1; }
[ -f "$CLEAN_WS/install/setup.bash" ] || { echo "ERROR: clean_ws is not built: ./build_clean.sh $profile"; exit 1; }
set +u
# shellcheck disable=SC1090,SC1091
source "$ROS_DIR/setup.bash"
# shellcheck disable=SC1091
source "$CLEAN_WS/install/setup.bash"
set -u
# ONNX Runtime for drive_core, installed inside clean_ws (after the system packages, so it shadows none of them)
[ -d "$CLEAN_WS/pydeps" ] && export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$CLEAN_WS/pydeps"
export CLEAN_WS CLEAN_PROFILE=$profile CLEAN_ROS_DIR=$ROS_DIR
export ROS_DOMAIN_ID=${CLEAN_DOMAIN_ID:-42}
export ROS_LOCALHOST_ONLY=${CLEAN_LOCALHOST_ONLY:-1}
export RMW_IMPLEMENTATION=${CLEAN_RMW:-rmw_fastrtps_cpp}
export ROS_LOG_DIR=$CLEAN_WS/log/ros
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 RCUTILS_COLORIZED_OUTPUT=1
mkdir -p "$ROS_LOG_DIR"

say()  { printf '[clean] %s\n' "$*"; }
BLOCK=0
block() { printf '[clean]   BLOCK  %s\n' "$*"; BLOCK=$((BLOCK + 1)); }
warn()  { printf '[clean]   warn   %s\n' "$*"; }
ok()    { printf '[clean]   ok     %s\n' "$*"; }

env_of() {  # <pid> <VAR> -> value ('' if unset), returns 1 if the environment is not readable
  [ -r "/proc/$1/environ" ] || return 1
  tr '\0' '\n' < "/proc/$1/environ" 2>/dev/null | sed -n "s/^$2=//p" | head -1
}

# ---------------------------------------------------------------- 1. isolation
isolation_check() {
  local - var entry bad=0 IFS=:
  set -f
  for var in AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH; do
    for entry in ${!var:-}; do
      [ -n "$entry" ] || continue
      # clean_ws/build/<pkg>: --symlink-install puts ament_python packages there (develop mode)
      case "$entry" in
        "$ROS_DIR"|"$ROS_DIR"/*|"$CLEAN_WS/install"|"$CLEAN_WS/install"/*|"$CLEAN_WS/build"/*|"$CLEAN_WS/pydeps") ;;
        *) block "isolation: $var contains $entry"; bad=1 ;;
      esac
    done
  done
  [ $bad = 0 ] && ok "isolation: AMENT/CMAKE/COLCON prefix, PYTHONPATH, LD_LIBRARY_PATH only $ROS_DIR + clean_ws (install, pydeps)"
}

# ---------------------------------------------------------------- 2. running ROS processes
RE_ROS='(^|/)ros2[[:space:]]|--ros-args|ros2cli\.daemon|/opt/ros/'
RE_DAEMON='ros2cli\.daemon|--name ros2-daemon|_ros2_daemon'
RE_SIM='sim_(lidar|oak|vesc|joystick)|f1tenth_sim_(sensors|joystick)'
RE_OBSERVER='ros2 (topic (hz|echo|list|info|bw|delay|find|type)|node (list|info)|param (list|get|describe|dump)|service (list|type)|action list|interface|doctor|wtf|pkg|daemon)( |$)'
RE_CLEAN="$CLEAN_WS/(install|tools)/|ros2 (launch clean_bringup|run clean_(drivers|drive))"
# clean_ws processes that conflict with what the target starts (others, e.g. camera next to drivers, are fine)
case $target in
  drivers) RE_CONFLICT='drivers\.launch\.py|all\.launch\.py|/vesc_bridge( |$)' ;;
  camera)  RE_CONFLICT='camera_test\.launch\.py|drive\.launch\.py|all\.launch\.py|/camera_node( |$)|/drive_core( |$)' ;;
  drive)   RE_CONFLICT='drive\.launch\.py|all\.launch\.py|camera_test\.launch\.py|/drive_core( |$)|/camera_node( |$)' ;;
  all)     RE_CONFLICT='.' ;;
  *)       RE_CONFLICT='' ;;
esac
SIM_SEEN=0
DEPTHAI_PIDS=''
scan_processes() {
  local dir pid cmd maps dom loc kind verdict note found=0
  for dir in /proc/[0-9]*; do
    pid=${dir#/proc/}
    [ "$pid" = "$$" ] && continue
    cmd=$(tr '\0' ' ' < "$dir/cmdline" 2>/dev/null) || continue
    [ -n "$cmd" ] || continue
    # loaded libraries (own processes only; others fall back to the command line)
    maps=$(grep -oshE 'librclc?p?p?\.so|depthai' "$dir/maps" 2>/dev/null | sort -u | tr '\n' ' ')
    [[ $maps == *depthai* ]] && DEPTHAI_PIDS+=" $pid"
    if ! [[ $cmd =~ $RE_ROS ]] && ! [[ $maps == *librcl* ]]; then
      continue
    fi
    if dom=$(env_of "$pid" ROS_DOMAIN_ID); then
      dom=${dom:-0}
      loc=$(env_of "$pid" ROS_LOCALHOST_ONLY); loc=${loc:-0}
    else
      dom='?' loc='?'
    fi
    if [[ $cmd =~ --ros-domain-id[[:space:]]+([0-9]+) ]]; then dom=${BASH_REMATCH[1]}; fi
    note=''
    if [[ $cmd =~ $RE_DAEMON ]]; then
      kind=daemon verdict=ok
      if [ "$dom" = "$ROS_DOMAIN_ID" ] && [ "$loc" != '?' ] && [ "$loc" != "$ROS_LOCALHOST_ONLY" ]; then
        note="started with ROS_LOCALHOST_ONLY=$loc: CLI answers may be wrong (shell target restarts it)"
      fi
    elif [[ $cmd =~ $RE_OBSERVER ]]; then
      kind=observer verdict=ok
    elif [[ $cmd =~ $RE_SIM ]]; then
      kind=sim
      if [ "$profile" != sim ]; then
        verdict=BLOCK note='simulation node running while the car profile starts'
      elif [ "$dom" = "$ROS_DOMAIN_ID" ] && [ "$loc" = "$ROS_LOCALHOST_ONLY" ]; then
        verdict=ok; SIM_SEEN=1
      else
        verdict=BLOCK note="needs ROS_DOMAIN_ID=$ROS_DOMAIN_ID ROS_LOCALHOST_ONLY=$ROS_LOCALHOST_ONLY: stop it (tools/sim_start.sh stop), start tools/sim_start.sh"
      fi
    elif [[ $cmd =~ $RE_CLEAN ]]; then
      kind=clean verdict=ok
      if [ "$dom" != "$ROS_DOMAIN_ID" ] && [ "$dom" != '?' ]; then
        note="clean_ws process on domain $dom (not this one)"
      elif [ -n "$RE_CONFLICT" ] && [[ $cmd =~ $RE_CONFLICT ]]; then
        verdict=BLOCK note="already running - '$target' would start it twice"
      fi
    else
      kind=ros verdict=BLOCK
    fi
    if [ $found = 0 ]; then
      printf '[clean]   %-6s %-7s %-6s %-4s %-8s %s\n' VERDICT PID DOMAIN LOC KIND COMMAND
      found=1
    fi
    printf '[clean]   %-6s %-7s %-6s %-4s %-8s %s\n' "$verdict" "$pid" "$dom" "$loc" "$kind" "${cmd:0:110}"
    [ -n "$note" ] && printf '[clean]          -> %s\n' "$note"
    [ "$verdict" = BLOCK ] && BLOCK=$((BLOCK + 1))
  done
  [ $found = 1 ] || ok 'no other ROS processes'
}

restart_stale_daemon() {
  local dir pid cmd loc
  for dir in /proc/[0-9]*; do
    pid=${dir#/proc/}
    cmd=$(tr '\0' ' ' < "$dir/cmdline" 2>/dev/null) || continue
    [[ $cmd =~ $RE_DAEMON ]] || continue
    [[ $cmd =~ --ros-domain-id[[:space:]]+${ROS_DOMAIN_ID}([[:space:]]|$) ]] || continue
    loc=$(env_of "$pid" ROS_LOCALHOST_ONLY) || continue
    if [ "${loc:-0}" != "$ROS_LOCALHOST_ONLY" ] || \
       [ "$(env_of "$pid" RMW_IMPLEMENTATION)" != "$RMW_IMPLEMENTATION" ]; then
      say "ros2 daemon for domain $ROS_DOMAIN_ID was started from another environment: restarting it"
      ros2 daemon stop >/dev/null 2>&1 || true
    fi
  done
}

# ---------------------------------------------------------------- 3. devices (car, passive: nothing is opened)
device_check() {   # <needs camera: 0|1>
  local needs_camera=$1 users
  if [ -e /dev/ttyACM0 ]; then
    users=$(fuser /dev/ttyACM0 2>/dev/null | tr -s ' ')
    if [ -n "$users" ]; then block "/dev/ttyACM0 (VESC) is open by PID$users"; else ok '/dev/ttyACM0 (VESC) present, not in use'; fi
  else
    warn '/dev/ttyACM0 (VESC) not present - vesc_driver will not connect'
  fi
  if ls /dev/input/js* >/dev/null 2>&1; then ok "joystick $(ls /dev/input/js* | tr '\n' ' ')"
  else warn 'no /dev/input/js* - joy_node has no device (dead-man stays released)'; fi
  if command -v lsusb >/dev/null 2>&1; then
    if lsusb | grep -qi ' 03e7:'; then ok 'OAK (Movidius 03e7) on USB'; else warn 'no OAK (03e7) on USB'; fi
  fi
  if [ -n "$DEPTHAI_PIDS" ]; then
    if [ "$needs_camera" = 1 ]; then block "depthai loaded by PID$DEPTHAI_PIDS (only one process can own the OAK)"
    else warn "depthai loaded by PID$DEPTHAI_PIDS"; fi
  fi
  if ip -br addr 2>/dev/null | grep -q ' 192\.168\.11\.'; then ok 'host has a 192.168.11.x address (T1 LiDAR UDP)'
  else warn 'no 192.168.11.x address on this host - the T1 LiDAR (UDP 192.168.11.2) is unreachable'; fi
}

pkg_prefix() {  # <package> -> prefix from AMENT_PREFIX_PATH or ''
  local - p IFS=:
  set -f
  for p in ${AMENT_PREFIX_PATH:-}; do
    [ -f "$p/share/ament_index/resource_index/packages/$1" ] && { echo "$p"; return 0; }
  done
  return 1
}

run_checks() {   # <mode: report|gate> <needs camera 0|1>
  local mode=$1 needs_camera=${2:-0} pkgs p missing=''
  say "profile=$profile  ROS $ROS_DISTRO ($ROS_DIR)  $RMW_IMPLEMENTATION  ROS_DOMAIN_ID=$ROS_DOMAIN_ID  ROS_LOCALHOST_ONLY=$ROS_LOCALHOST_ONLY"
  isolation_check
  pkgs='clean_msgs clean_drivers clean_drive clean_bringup vesc_msgs ackermann_msgs'
  [ "$profile" = car ] && pkgs+=' vesc_driver sllidar_ros2 joy'
  for p in $pkgs; do pkg_prefix "$p" >/dev/null || missing+=" $p"; done
  if [ -z "$missing" ]; then ok "packages: $pkgs"; else block "packages not found:$missing (./build_clean.sh $profile)"; fi
  scan_processes
  [ "$profile" = car ] && device_check "$needs_camera"
  if [ "$profile" = sim ] && [ $SIM_SEEN = 0 ]; then
    warn 'sim nodes are not running on this domain - start: tools/sim_start.sh'
  fi
  if [ "$mode" = report ]; then
    if [ -f "$CLEAN_WS/src/third_party/MANIFEST.sha256" ]; then
      "$CLEAN_WS/tools/import_third_party.sh" --check 2>&1 | sed 's/^/[clean]   /'
    fi
    python3 - "$profile" <<'PY' 2>&1 | sed 's/^/[clean]   /'
import importlib, sys
mods = ['numpy', 'cv2', 'rclpy', 'yaml', 'PIL', 'onnxruntime'] + (['depthai'] if sys.argv[1] == 'car' else [])
for name in mods:
    try:
        m = importlib.import_module(name)
        print(f'ok     python {name} {getattr(m, "__version__", "")} ({getattr(m, "__file__", "")})')
    except Exception as error:  # noqa: BLE001
        print(f'warn   python {name} not importable: {type(error).__name__}: {error}')
PY
  fi
  if [ $BLOCK -gt 0 ]; then
    if [ "${CLEAN_FORCE:-0}" = 1 ]; then say "$BLOCK blocking item(s) - CLEAN_FORCE=1, continuing anyway"; return 0; fi
    say "$BLOCK blocking item(s): stop them first (or CLEAN_FORCE=1, not recommended)"
    exit 2
  fi
  say 'checks passed'
}

case $target in
  check)
    run_checks report 1 ;;
  drivers)
    run_checks gate 0
    exec ros2 launch clean_bringup drivers.launch.py "profile:=$profile" "$@" ;;
  camera)
    run_checks gate 1
    exec ros2 launch clean_bringup camera_test.launch.py "profile:=$profile" "$@" ;;
  drive|all)
    launch=$(pkg_prefix clean_bringup)/share/clean_bringup/launch/$target.launch.py
    [ -f "$launch" ] || { say "$target.launch.py is not installed: ./build_clean.sh $profile"; exit 1; }
    run_checks gate 1
    exec ros2 launch clean_bringup "$target.launch.py" "profile:=$profile" "$@" ;;
  estop)
    exec ros2 run clean_drivers estop_keyboard "$@" ;;
  bench)
    exec python3 "$CLEAN_WS/tools/drive_bench.py" "$@" ;;
  watch)
    restart_stale_daemon
    exec python3 "$CLEAN_WS/tools/drive_watch.py" --profile "$profile" "$@" ;;
  probe)
    exec python3 "$CLEAN_WS/tools/perf_probe.py" --profile "$profile" "$@" ;;
  selftest)
    exec python3 "$CLEAN_WS/tools/bridge_selftest.py" "$@" ;;
  test)
    cd "$CLEAN_WS" || exit 1
    dirs=(src/clean_drivers/test)
    [ -d src/clean_sim/test ] && dirs+=(src/clean_sim/test)
    [ -d src/clean_drive/test ] && dirs+=(src/clean_drive/test)
    exec python3 -m pytest -q -p no:cacheprovider "${dirs[@]}" "$@" ;;
  shell)
    restart_stale_daemon
    exec /bin/bash --noprofile --rcfile "$CLEAN_WS/tools/shell_rc.bash" -i ;;
  exec)
    [ $# -gt 0 ] || usage
    restart_stale_daemon
    exec "$@" ;;
  *)
    usage ;;
esac
