# drive_core status on /clean/drive/state, 2 Hz (clean_drive/drive_core/README.md). Read by tools/drive_watch.py.
std_msgs/Header header
string  mode                 # WAIT_INPUTS | HOLD | DRIVE | RED_STOP | STALE | FAULT
string  reason               # why it is not driving ('' in DRIVE)
string  model                # folder name under models/
string  backend              # e.g. "onnxruntime 1.23.2 CPUExecutionProvider x1"
# the newest command and what it was made from
float32 cmd_speed_mps        # sent on /ackermann_cmd (0 unless DRIVE)
float32 cmd_steer_rad        # + = left
float32 policy_speed_mps     # what the model wanted (NaN when it was not asked)
float32 policy_steer_rad
float32 measured_speed_mps   # /sensors/core, the model's speed input
bool    guard_stop           # traffic-light guard: red light (3rd picture in a row)
float32 red_probability      # the guard's answer for the newest picture (NaN when it was not asked)
string  bridge_state         # vesc_bridge: RUNNING | DEADMAN | ESTOP | CMD_TIMEOUT ('' = not seen)
# how old the inputs of the newest tick were
float32 camera_age_s         # exposure -> tick
float32 scan_age_s           # scan stamp -> tick
float32 speed_age_s          # last new /sensors/core message -> tick
float32 bridge_age_s
# the ticks since the previous state message (5 at 10 Hz / 2 Hz)
float32 tick_ms_median       # one whole tick: inputs, model, command
float32 tick_ms_max
float32 picture_ms           # medians of the three parts of a model step
float32 policy_ms
float32 guard_ms
float32 period_ms_max        # longest time between two commands (100 = on time at 10 Hz)
# counters since the node started
uint32  ticks
uint32  model_steps
uint32  late_ticks           # command more than half a period late
uint32  stale_ticks          # picture, scan or speed too old: speed 0 was sent
uint32  camera_frames        # frames received from the camera
float32 camera_fps           # over the time since the previous state message
