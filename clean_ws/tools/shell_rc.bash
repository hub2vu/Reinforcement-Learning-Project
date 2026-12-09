# clean_ws interactive shell (./run_clean.sh <car|sim> shell). The environment is already isolated by
# run_clean.sh; this only re-sources the two setup files for tab completion and sets a prompt.
set +u
# shellcheck disable=SC1090,SC1091
source "${CLEAN_ROS_DIR:-/opt/ros/humble}/setup.bash"
# shellcheck disable=SC1091
source "$CLEAN_WS/install/setup.bash"
PS1="\[\e[1;32m\](clean:${CLEAN_PROFILE} d${ROS_DOMAIN_ID})\[\e[0m\] \w\$ "
cd "$CLEAN_WS" || true
echo "clean_ws shell: profile=$CLEAN_PROFILE ROS_DOMAIN_ID=$ROS_DOMAIN_ID ROS_LOCALHOST_ONLY=$ROS_LOCALHOST_ONLY $RMW_IMPLEMENTATION (exit to leave)"
echo "  ros2 topic hz /scan | ros2 topic echo /clean/vesc/state --once | ros2 topic info -v /commands/motor/duty_cycle"
