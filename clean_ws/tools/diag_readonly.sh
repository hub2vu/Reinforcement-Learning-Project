#!/usr/bin/env bash
# clean_ws - Stage 1 read-only environment diagnosis.
# Runs on the Jetson (real car) and on the WSL simulation host.
#
#   bash ~/clean_ws/tools/diag_readonly.sh | tee ~/clean_ws/diag_$(hostname)_$(date +%Y%m%d_%H%M%S).txt
#
# Guarantees: prints to stdout only. Does not open serial/USB devices, does not
# publish ROS topics, does not start the ros2 daemon (--no-daemon), does not run
# jetson_clocks / nvpmodel -m, and does not edit ~/.bashrc, systemd or any workspace.
export COLUMNS=200 SYSTEMD_PAGER=cat
sec()  { printf '\n===== %s =====\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }
ROS_SETUP=$(ls /opt/ros/*/setup.bash 2>/dev/null | head -1)

# ---------------------------------------------------------------- 1. platform
sec "1-1. Platform"
. /etc/os-release 2>/dev/null && echo "OS        : $PRETTY_NAME"
echo "Kernel    : $(uname -srm)"
[ -r /proc/device-tree/model ] && echo "Board     : $(tr -d '\0' </proc/device-tree/model)"
[ -f /etc/nv_tegra_release ] && echo "L4T       : $(head -1 /etc/nv_tegra_release)"
dpkg-query -W -f='Package   : ${Package} ${Version}\n' nvidia-jetpack nvidia-l4t-core 2>/dev/null
grep -qi microsoft /proc/version && echo "Host      : WSL2 (simulation host, no Jetson hardware)"
echo "CPU cores : $(nproc)"
free -h | sed -n '1,2p'

sec "1-2. Power mode / GPU"
if have nvpmodel; then nvpmodel -q 2>&1 | head -4; else echo "nvpmodel  : not available"; fi
have jetson_clocks && echo "jetson_clocks: present (not executed)"
have tegrastats && echo "tegrastats: present (use: tegrastats --interval 1000)"
if have nvidia-smi; then nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1
elif [ -x /usr/lib/wsl/lib/nvidia-smi ]; then /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1
else echo "nvidia-smi: not available"; fi
if [ -f /usr/local/cuda/version.json ]; then grep -m1 -A1 '"cuda"' /usr/local/cuda/version.json | tr -d ' \n'; echo
elif have nvcc; then nvcc --version | tail -1; else echo "CUDA      : not found"; fi
dpkg-query -W -f='${Package} ${Version}\n' 'libnvinfer*' 'tensorrt*' 'libcudnn*' 2>/dev/null | sort -u | head -6
[ -x /usr/src/tensorrt/bin/trtexec ] && echo "trtexec   : /usr/src/tensorrt/bin/trtexec"

sec "1-3. ROS 2 / Python libraries"
echo "ROS distros: $(ls /opt/ros 2>/dev/null | tr '\n' ' ')"
(
  [ -n "$ROS_SETUP" ] && . "$ROS_SETUP"
  python3 - <<'PY'
import importlib, sys
print(f"python     {sys.version.split()[0]}")
for name in ["numpy", "cv2", "torch", "torchvision", "tensorrt", "pycuda", "onnx", "onnxruntime",
             "depthai", "rclpy", "cv_bridge", "serial"]:
    try:
        m = importlib.import_module(name)
        v = getattr(m, "__version__", "ok")
        extra = ""
        if name == "torch":
            extra = f"  cuda_available={m.cuda.is_available()} cuda={m.version.cuda}"
        elif name == "cv2":
            try:
                extra = f"  cuda_devices={m.cuda.getCudaEnabledDeviceCount()}"
            except Exception:
                extra = "  (no cv2.cuda)"
        elif name == "onnxruntime":
            extra = f"  providers={m.get_available_providers()}"
        print(f"{name:10s} {v}{extra}")
    except Exception as e:
        print(f"{name:10s} -- not available ({type(e).__name__})")
PY
)

# ---------------------------------------------------------------- 2. devices
sec "2-1. Device nodes"
for g in '/dev/video*' '/dev/ttyACM*' '/dev/ttyUSB*' '/dev/sensors/*' '/dev/input/js*' '/dev/rplidar' '/dev/vesc'; do
  out=$(ls -l $g 2>/dev/null); [ -n "$out" ] && echo "$out" || echo "$g : none"
done
ls -l /dev/serial/by-id 2>/dev/null || echo "/dev/serial/by-id : none"

sec "2-2. USB (OAK=03e7, VESC/STM32=0483, CP210x=10c4, Logitech=046d)"
if have lsusb; then lsusb | grep -iE '03e7|0483|10c4|046d|1a86|2341' || echo "(no matching USB device)"; lsusb | wc -l | xargs echo "total USB devices:"
else echo "lsusb: not installed"; fi
echo "udev rules: $(ls /etc/udev/rules.d 2>/dev/null | tr '\n' ' ')"

sec "2-3. LiDAR network (SLLIDAR T1 over UDP, team default 192.168.11.2:8089) - passive check, no ping"
ip -br addr 2>/dev/null | grep -v '^lo'
ip neigh show 2>/dev/null | grep -E '192\.168\.11\.' || echo "(no ARP entry for 192.168.11.x)"

# ---------------------------------------------------------------- 3. running
sec "3-1. Running ROS / driver processes"
ps -eo pid,user,etime,pcpu,pmem,args --sort=-pcpu 2>/dev/null \
  | grep -E 'ros2|_node|sllidar|vesc|depthai|joy_|receiver\.py|sim_(lidar|oak|vesc|joystick)|hybrid|run_node\.py|python3 .*launch' \
  | grep -vE 'grep|diag_readonly' || echo "(none)"

sec "3-2. ros2 node list (--no-daemon) per domain"
if [ -n "$ROS_SETUP" ]; then
  for d in 0 2 42; do
    nodes=$( . "$ROS_SETUP"; export ROS_DOMAIN_ID=$d; timeout 10 ros2 node list --no-daemon 2>/dev/null )
    echo "ROS_DOMAIN_ID=$d : ${nodes:-(none)}" | sed '2,$s/^/                  /'
  done
fi

sec "3-3. systemd / autostart"
echo "PID 1: $(ps -p 1 -o comm= 2>/dev/null)"
systemctl list-units --type=service --all --no-pager --plain 2>/dev/null \
  | grep -iE 'ros|f1tenth|vesc|lidar|oak|drive|joy|autodrive' || echo "(no matching system services)"
systemctl --user list-units --type=service --all --no-pager --plain 2>/dev/null \
  | grep -iE 'ros|f1tenth|vesc|lidar|oak|drive|joy' || echo "(no matching user services)"
ls /etc/systemd/system/*.service 2>/dev/null | grep -iE 'ros|f1tenth|vesc|lidar|oak|drive|joy' || true
ls ~/.config/autostart /etc/xdg/autostart 2>/dev/null | grep -iE 'ros|drive|car' || true
crontab -l 2>/dev/null | grep -v '^#' || echo "(no user crontab)"

# ---------------------------------------------------------------- 4. existing config (read-only)
sec "4-1. ~/.bashrc ROS lines (read-only view)"
grep -nE 'source|ROS_|RMW_|CYCLONE|FASTRTPS|_ws' ~/.bashrc 2>/dev/null || echo "(none)"

sec "4-2. Workspaces in \$HOME"
for d in "$HOME"/*/; do
  if [ -d "$d/install" ] || [ -d "$d/src" ] || [ -d "$d/ws/install" ]; then echo "  ${d%/}"; fi
done

sec "4-3. Key parameter files"
find "$HOME" -maxdepth 10 \( -path '*/build' -o -path '*/log' -o -path '*/.git' -o -path '*/.cache' -o -path "$HOME/clean_ws" \) -prune -o \
     \( -name 'vesc_config.yaml' -o -name 'vesc.yaml' -o -name 'confirmed.yaml' -o -name 'sllidar_t1_launch.py' \
        -o -name 'depthai_ros_driver*.yaml' -o -name 'bev_config.json' \) -print 2>/dev/null | grep -v '/install/' | sort | while read -r f; do
  echo "--- $f"
  case "$f" in
    *vesc*.yaml)  grep -E 'port|duty_cycle_(min|max)|servo_(min|max)|speed_(min|max)|speed_to_erpm|steering_angle_to_servo' "$f" | sed 's/^ */    /' ;;
    *confirmed.yaml) grep -E '"(servo_center|servo_min|servo_max|steering_sign|max_wheel_angle_deg|wheelbase_m|speed_to_erpm_gain|scan_yaw_deg|raw_blind_half_angle_deg|lidar_x_m|max_manual_duty|auto_duty_limit|cruise_speed_mps)"' "$f" | sed 's/^ */    /' ;;
    *sllidar_t1_launch.py) grep -E "LaunchConfiguration\('(channel_type|udp_ip|udp_port|serial_port|frame_id|scan_mode|scan_frequency)'" "$f" | sed 's/^ */    /' ;;
    *) head -c 600 "$f"; echo ;;
  esac
done

sec "4-4. Driver packages resolvable from the user's normal shell"
bash -ic 'for p in vesc_driver vesc_msgs vesc_ackermann serial_driver io_context sllidar_ros2 depthai_ros_driver depthai_bridge joy ackermann_msgs cv_bridge; do
  printf "  %-20s %s\n" "$p" "$(ros2 pkg prefix $p 2>/dev/null || echo "-- not found")"; done
  echo "  RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-<unset: rmw_fastrtps_cpp>}  ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-<unset>}"' 2>/dev/null
dpkg-query -W -f='  apt: ${Package} ${Version}\n' 'ros-*-serial-driver' 'ros-*-io-context' 'ros-*-joy' 'ros-*-ackermann-msgs' 2>/dev/null

sec "4-5. Joystick model (for E-stop button mapping)"
cat /proc/bus/input/devices 2>/dev/null | grep -B1 -A4 -iE 'js[0-9]' | grep -E '^N:|Handlers' || echo "(no joystick input device)"

sec "done"
echo "clean_ws exists: $( [ -d "$HOME/clean_ws" ] && echo yes || echo no )"
