# vesc_bridge status, 10 Hz on /clean/vesc/state (docs/ARCHITECTURE.md 4.1, 5.2)
std_msgs/Header header
string  state                # RUNNING | ESTOP | DEADMAN | CMD_TIMEOUT
string  reason               # why the car is not RUNNING (human readable), '' when RUNNING
bool    armed                # false = /commands/* are not published (duty/servo = what would be sent)
bool    estop_latched
bool    estop_release_pending  # release requested; waiting for a dead-man re-press
bool    deadman_ok
float32 cmd_age_s            # since the last /ackermann_cmd arrived (inf = never)
float32 joy_age_s            # since the last /joy arrived (inf = never)
float32 cmd_speed_mps        # as received
float32 cmd_steer_rad        # as received
float32 target_speed_mps     # after clipping to [0, max_speed_mps]; 0 when not RUNNING
float32 measured_speed_mps   # /sensors/core speed / speed_to_erpm_gain, NaN when stale
float32 feedback_age_s       # since the last /sensors/core arrived (inf = never)
string  speed_phase          # STOP | BREAKAWAY | TRACK | COAST | FF_ONLY | LAUNCH_FAIL
float32 duty
float32 servo
