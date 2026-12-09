#!/usr/bin/env bash
# clean_ws isolated build (docs/ARCHITECTURE.md 5.1): only /opt/ros/humble is sourced, only src/ is built.
#
#   ./build_clean.sh <car|sim> [extra colcon args, e.g. --packages-select clean_drivers]
#     car : --packages-skip clean_sim (simulation only; it is not copied to the board either).
#           third_party vesc_driver needs ros-humble-serial-driver, present on the Jetson
#     sim : --packages-skip vesc_driver sllidar_ros2 (WSL has no serial_driver; both are car-only)
#
# Restarts itself under `env -i`; colcon user defaults/mixins are ignored (COLCON_HOME=clean_ws/.colcon).
# Output stays in clean_ws/{build,install,log}.
set -uo pipefail
CLEAN_WS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)

if [ "${CLEAN_ISOLATED:-}" != 1 ]; then
  colcon_bin=$(command -v colcon || true)
  keep=("HOME=$HOME" CLEAN_ISOLATED=1 "CLEAN_COLCON=$colcon_bin")
  for v in USER LOGNAME TERM LANG LC_ALL CLEAN_ROS_DIR MAKEFLAGS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  path=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
  [ -d /usr/local/cuda/bin ] && path=/usr/local/cuda/bin:$path
  exec env -i "${keep[@]}" "PATH=$path" /bin/bash --noprofile --norc "$CLEAN_WS/build_clean.sh" "$@"
fi

profile=${1:-}
case $profile in car|sim) shift ;; *) sed -n '2,9p' "$CLEAN_WS/build_clean.sh"; exit 1 ;; esac
ROS_DIR=${CLEAN_ROS_DIR:-/opt/ros/humble}
colcon=${CLEAN_COLCON:-}
[ -n "$colcon" ] && [ -x "$colcon" ] || { echo "ERROR: colcon not found (apt: python3-colcon-common-extensions)"; exit 1; }
[ -f "$ROS_DIR/setup.bash" ] || { echo "ERROR: $ROS_DIR/setup.bash not found"; exit 1; }
[ -d "$CLEAN_WS/src/third_party/vesc/vesc_msgs" ] || { echo "ERROR: run tools/import_third_party.sh first"; exit 1; }
set +u
# shellcheck disable=SC1090
source "$ROS_DIR/setup.bash"
set -u
export COLCON_HOME=$CLEAN_WS/.colcon
mkdir -p "$COLCON_HOME"
# system Python packages only for the build, unless colcon itself was installed with pip --user
case $colcon in "$HOME"/*) ;; *) export PYTHONNOUSERSITE=1 ;; esac

args=(build --base-paths src --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release)
[ "$profile" = sim ] && args+=(--packages-skip vesc_driver sllidar_ros2)
[ "$profile" = car ] && args+=(--packages-skip clean_sim)
cd "$CLEAN_WS" || exit 1
echo "[clean] build profile=$profile: $colcon ${args[*]} $*"
"$colcon" "${args[@]}" "$@"
rc=$?
if [ $rc = 0 ]; then
  echo "[clean] underlays chained by install/setup.bash (must be $ROS_DIR only):"
  grep -E '^COLCON_CURRENT_PREFIX="/' install/setup.bash | sed 's/^COLCON_CURRENT_PREFIX=/[clean]   /'
fi
exit $rc
