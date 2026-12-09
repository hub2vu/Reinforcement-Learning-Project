# clean_ws 아키텍처 설계 (2단계: 디렉토리 · 토픽, 3단계 구현 반영)

작성 2026-11-25, 3단계(드라이버) 구현 후 갱신 (§10). 대상: Jetson 실차(OAK-D Lite + SLLIDAR T1 + VESC)와 WSL 시뮬레이션(Unity AutoDRIVE) 양쪽에서
같은 코드로 도는 독립 주행 스택. 기존 워크스페이스·`~/.bashrc`·systemd 는 읽기만 하고, 모든 산출물은 `~/clean_ws` 안에 둔다.

## 0. 확정된 결정

| # | 결정 | 근거 |
|---|---|---|
| D1 | 카메라 640×360 (16:9). OAK 온디바이스 ISP 1/3 + 180° 회전. 1112 BEV 행렬을 0.5 배 스케일해 재사용 | 640×480 은 화각이 잘려 보정 무효. 스케일 오차 8e-15 m (§5.4) |
| D2 | 속도 제어는 duty = 피드포워드 + PI (팀 1112 제어기 계수) | VESC 내부 속도 PID 튜닝 상태를 모름 |
| D3 | `vesc_msgs`, `vesc_driver`, `sllidar_ros2` 는 원본 그대로 `src/third_party/` 에 복사 (수정 금지, SHA256 기록) | `run_clean.sh` 가 `/opt/ros/humble` + `clean_ws` 만 source 하므로 |

## 1. 설계 원칙

1. **환경 격리**: `run_clean.sh` 는 `env -i` 로 빈 환경에서 다시 시작해 `/opt/ros/humble` 과 `~/clean_ws/install` 만 source 한다.
   `ROS_DOMAIN_ID=42`, `ROS_LOCALHOST_ONLY=1` (기본값). 기존 스택(도메인 2)과 DDS 수준에서 섞이지 않는다.
2. **영상은 ROS 를 거치지 않는다**: 실차에서는 `drive_core` 프로세스가 OAK 를 직접 연다(DepthAI). 신호등·BEV·정책·FSM 이 같은
   프로세스에서 같은 프레임 객체를 공유한다. 시뮬레이션만 `sim_oak` 가 별도 프로세스라 JPEG 토픽을 받는다(불가피).
3. **안전 경계는 별도 프로세스**: 액추에이터 안전장치(`vesc_bridge`)는 `drive_core` 와 다른 프로세스다. `drive_core` 가 죽거나 멈춰도
   0.2 s 명령 타임아웃으로 정지한다. 둘 사이는 20 Hz `AckermannDriveStamped`(수십 바이트)라 직렬화 비용은 무시할 수준이다.
4. **실차/시뮬 동일 코드**: 하드웨어 경계 토픽(`/scan`, `/sensors/core`, `/joy`, `/commands/*`)은 실차 드라이버와 기존 sim 노드가
   이름·형식이 같다. clean 노드는 프로파일(`car` / `sim`) 파라미터만 다르다.
5. **기본 무장해제**: `arm:=false`(기본)이면 `vesc_bridge` 는 `/commands/*` 퍼블리셔 자체를 만들지 않는다. 계산 결과는 상태 토픽으로만 낸다.
6. **최신값만 처리**: 모든 센서 구독은 best-effort · depth 1. 콜백은 참조만 저장하고, 무거운 처리는 20 Hz 제어 틱에서 한 번만 한다.

### 1.1 개발 구조 규칙 (최우선)

사람이 읽고 이해해서 개발할 수 있는 구조가 최우선이다. AI 채팅 로그가 있어야만 고칠 수 있는 코드는 받지 않는다.

1. **노드 하나 = 폴더 하나.** 폴더 안의 `node.py` 는 ROS 배선(구독·발행·타이머)만 하고, 판단·계산은 같은 폴더의
   ROS 없는 파일에 둔다. 각 폴더의 `README.md` 에 입력·출력 토픽, 파라미터 위치, 시험 위치를 적는다.
2. **중복 금지.** 같은 코드의 사본을 두지 않는다. 여러 곳에서 쓰는 코드는 한 폴더에 두고 import 한다
   (예: `camera/frame_source.py` 를 `camera_node` 와 4단계 `drive_core` 가 함께 쓴다).
3. **실행 중 바꿔 끼우기 금지.** 함수·메서드를 실행 시점에 교체하지 않는다. 동작 선택은 YAML 파라미터로만 하고,
   환경변수로 동작을 바꾸지 않는다 (`CLEAN_*` 는 실행기의 도메인·격리 설정에만 쓴다).
4. **시험은 폴더 이름을 따른다.** `test/<노드 폴더 이름>/`.
5. 4단계 주행부(`drive_core`)는 처음부터 다시 설계해 2026-11-30 에 구현했다 (§11). 아래 §5.3–5.8 은 이전 초안으로,
   구현과 다르다 (BEV·FSM·터널 모드 없음: 학습한 모델 하나가 카메라 + LiDAR + 속도로 판단한다).

### 1.2 연산 규칙: 자율주행에 맞게 빠르고 가볍게

두 번째 철학이다. §1.1(사람이 이해하는 구조)과 충돌하면 §1.1 이 우선한다. 즉 가벼움은 최적화 기교가 아니라
**단순한 알고리즘과 단순한 구조를 고르는 것**으로 얻는다. 레거시처럼 무거운 탐색을 네이티브 라이브러리 수십 개와
캐시로 빠르게 만드는 방식은 쓰지 않는다.

1. **센서 토픽 하나에 구독자 하나, 디코드 한 번.** 같은 스캔·영상을 여러 프로세스가 각자 풀지 않는다.
2. **필요 없는 고주기 토픽은 받지 않는다.** 250 Hz IMU 같은 입력은 꼭 필요할 때만, 필요한 주기로만 쓴다.
3. **주기 고정, 일의 양 고정.** 제어 루프는 정해진 주기로 돌고, 한 틱의 계산량에 상한이 있다.
   "남은 시간만큼 더 탐색"하는 구조는 쓰지 않는다. 목표: 한 틱이 주기의 30 % 이내.
4. **핫 패스에 문자열·JSON 없음.** 노드 사이는 타입 메시지로, 주행에 필요한 최소 필드만 보낸다.
5. **영상은 ROS 를 거치지 않는다** (실차). 점·픽셀 단위 Python for 문 없음, 버퍼는 미리 잡아 재사용한다.
6. **진단은 꺼져 있는 것이 기본**이고, 켜도 저주기(≤ 10 Hz)다.
7. **예산을 적고 잰다.** 노드 폴더의 `README.md` 에 CPU 예산과 콜백 수를 적고, `./run_clean.sh <p> probe` 로 확인한다.
   예산을 넘으면 기능을 줄이거나 구현을 바꾼다 (예: rclpy 는 콜백 1 회당 약 0.7 ms 를 쓰므로(WSL 실측),
   콜백이 많은 노드는 C++ 로 옮긴다).

## 2. 디렉토리 구조

```text
~/clean_ws/
├── run_clean.sh                 # 격리 실행기 (§5.1)
├── build_clean.sh               # 격리 빌드: /opt/ros/humble 만 source, src/ 만 빌드
├── README.md
├── docs/ARCHITECTURE.md         # 이 문서
├── models/                      # 모델 파일 + <name>.spec.yaml (입출력 계약, §5.6). 패키지에 넣지 않음
├── tools/
│   ├── diag_readonly.sh         # 1단계 진단 (읽기 전용)
│   ├── import_third_party.sh    # 원본 복사 + MANIFEST.sha256 (원본은 읽기만)
│   ├── sim_up.sh                # 수신부(clean_sim/receiver) 실행. ROS 프로세스가 아니다 (§12)
│   ├── sim_start.sh             # 수신부 + drivers 런치(센서 노드 셋, unity_vesc, vesc_bridge) 를 한 번에
│   ├── perf_probe.py            # 토픽 주기 + 프로세스별 CPU 스냅샷 (run_clean.sh <p> probe)
│   ├── bridge_selftest.py       # vesc_bridge 종단 시험: 전용 도메인 77, 하드웨어 없음 (run_clean.sh <p> selftest)
│   ├── bag_frame.py             # 팀 bag 의 카메라 프레임 1장 → 640x360 PNG (bag 은 읽기 전용, 방향 비교용)
│   └── shell_rc.bash            # run_clean.sh <p> shell 의 프롬프트
└── src/
    ├── third_party/             # D3: 원본 그대로 (수정 금지)
    │   ├── MANIFEST.sha256      # 출처 경로, git rev, 파일별 해시
    │   ├── vesc/vesc_msgs/
    │   ├── vesc/vesc_driver/    # 실차 전용 (serial_driver 필요 → sim 빌드에서 skip)
    │   └── sllidar_ros2/        # 실차 전용 (sim 은 sim_lidar)
    ├── clean_msgs/              # ament_cmake: DriveState.msg, VescBridgeState.msg
    ├── clean_drivers/           # ament_python
    │   ├── clean_drivers/           # 노드 하나 = 폴더 하나 (각 폴더에 README.md)
    │   │   ├── vesc_bridge/
    │   │   │   ├── node.py          # ROS 배선만: /ackermann_cmd → duty/servo
    │   │   │   ├── safety.py        # 정지 판정 ESTOP/DEADMAN/CMD_TIMEOUT (ROS 없는 순수 로직)
    │   │   │   └── vesc_math.py     # 피드포워드+PI, 서보 매핑 (ROS 없는 순수 함수)
    │   │   ├── estop_keyboard/
    │   │   │   └── node.py          # 키보드 E-Stop
    │   │   └── camera/
    │   │       ├── frame_source.py  # DepthAISource(실차, 프로세스 내) / RosCompressedSource(sim)
    │   │       └── node.py          # camera_node: 단독 시험용 (주행 시에는 띄우지 않음)
    │   └── test/                    # pytest (ROS 불필요), 노드 폴더와 같은 이름: vesc_bridge/, camera/
    ├── clean_drive/             # ament_python: 단일 프로세스 주행 파이프라인
    │   ├── clean_drive/
    │   │   ├── drive_core.py        # 노드: 20 Hz 제어 루프 + 스레드 구성
    │   │   ├── bev.py               # 사전계산 LUT cv2.remap / torch grid_sample
    │   │   ├── traffic_light.py     # 비동기 워커 + hsv | onnx | tensorrt
    │   │   ├── camera_policy.py     # CNN 인코더 + LSTM 인터페이스
    │   │   ├── lidar_policy.py      # ftg (NumPy) | mlp | cnn1d
    │   │   ├── scan_features.py     # LaserScan 벡터화 전처리, 벽 감지
    │   │   ├── fsm.py               # 모드 FSM (순수 로직)
    │   │   └── backends.py          # dummy | torch | tensorrt | onnx 로더
    │   └── test/                    # pytest (ROS 불필요)
    └── clean_bringup/           # ament_python: 런치 + 설정
        ├── launch/
        │   ├── drivers.launch.py    # 드라이버 계층 (프로파일별)
        │   ├── camera_test.launch.py
        │   ├── drive.launch.py      # drive_core
        │   └── all.launch.py        # drivers + drive
        └── config/
            ├── car.yaml / sim.yaml          # clean 노드 파라미터 (프로파일)
            ├── bev_calibration.yaml         # 1112 H (값 복사 + 원본 SHA256), 640×360 변환은 코드에서
            ├── car_vesc_driver.yaml         # 팀 vesc_config.yaml 값 (복사)
            ├── car_sllidar.yaml             # T1 UDP 파라미터
            └── sim_sensors.yaml             # clean_sim 의 sim_joystick / sim_lidar / sim_oak 파라미터 (§12)
```

패키지 이름은 모두 `clean_` 접두사로 기존 패키지와 겹치지 않게 했다.

## 3. 프로세스 구성

### 3.1 실차 (`car`) - 5 개 프로세스 (+ 선택 1)

```text
 ┌──────────────────────── drive_core (단일 프로세스, Python) ──────────────────────────┐
 │ [DepthAI 스레드] OAK-D Lite 640x360 BGR @30 fps (온디바이스 ISP 1/3, 180° 회전)       │
 │        │ 최신 프레임 1장 (참조 교체, ROS 직렬화·호스트 변환 없음)                         │
 │        ├──> [신호등 워커 10 Hz] 상단 ROI → RED / GREEN / NONE + conf                  │
 │        └──> [제어 루프 20 Hz] 밝기(V) → BEV LUT(100x150) → CameraPolicy(CNN+LSTM) ─┐  │
 │                 /scan 최신값 → ScanFeatures → LidarPolicy(FTG) ─────────────────────┤  │
 │                                                       FSM ──> /ackermann_cmd 20 Hz ─┘  │
 └────────────────────────────────────────────────────────────────────────────────────────┘
  sllidar_node ──/scan 30 Hz──────────────> drive_core
  vesc_driver  ──/sensors/core────────────> drive_core (정지선 추측항법), vesc_bridge (PI)
  joy_node     ──/joy─────────────────────> vesc_bridge (데드맨 · E-Stop 버튼)
  estop_keyboard ──/estop─────────────────> vesc_bridge, drive_core          (선택)
  vesc_bridge 50 Hz ──/commands/motor/duty_cycle, /commands/servo/position──> vesc_driver ──> /dev/ttyACM0
                     (arm:=true 일 때만 퍼블리셔 생성)
```

### 3.2 시뮬레이션 (`sim`)

```text
 Unity(Windows) ⇄ receiver ─┬─ sim_lidar    ──/scan
  (전부 clean_sim 의 코드,   ├─ sim_oak      ──/oak/rgb/image_raw/compressed (1280x720 JPEG, Unity 것 그대로)
   §12. receiver 는 ROS 를   ├─ unity_vesc   ──/sensors/core      <== /commands/*
   쓰지 않는 프로세스)        └─ sim_joystick ──/joy (Q+E = buttons 8+9)
 drive_core : RosCompressedSource - JPEG 를 저장만 하고 제어 틱에서만 IMREAD_REDUCED_COLOR_2 로 디코드
              (= 640x360, 실차와 같은 픽셀 좌표계: u_1280 = 2·u_640 + 0.5)
 vesc_bridge: 실차와 동일
```

## 4. 토픽 명세

| 토픽 | 타입 | 발행 | 구독 | 주기 | QoS |
|---|---|---|---|---|---|
| `/scan` | sensor_msgs/LaserScan | sllidar_node / sim_lidar | drive_core (유일) | 입력 30 Hz, 처리 20 Hz | sub best_effort, depth 1 |
| `/oak/rgb/image_raw/compressed` | sensor_msgs/CompressedImage | sim_oak (sim 전용) | drive_core (sim) | 30 Hz | sub best_effort, depth 1 |
| `/sensors/core` | vesc_msgs/VescStateStamped | vesc_driver / sim_vesc | vesc_bridge, drive_core | 실차 5–7 Hz 불규칙, sim 50 Hz | sub best_effort, depth 1 |
| `/joy` | sensor_msgs/Joy | joy_node / sim_joystick | vesc_bridge | ≈50 Hz | sub best_effort, depth 1 |
| `/ackermann_cmd` | ackermann_msgs/AckermannDriveStamped | drive_core | vesc_bridge | 20 Hz | pub reliable depth 1 / sub best_effort depth 1 (어떤 퍼블리셔든 수신) |
| `/estop` | std_msgs/Bool | estop_keyboard (누구나 가능) | vesc_bridge, drive_core | True: 이벤트 + 2 Hz 재발행, False: 1 회 | pub reliable + transient_local / sub best_effort volatile (`ros2 topic pub` 도 수신) |
| `/commands/motor/duty_cycle` | std_msgs/Float64 | vesc_bridge (**arm 시만**) | vesc_driver / sim_vesc | 50 Hz | reliable, depth 1 |
| `/commands/servo/position` | std_msgs/Float64 | vesc_bridge (**arm 시만**) | vesc_driver / sim_vesc | 50 Hz | reliable, depth 1 |
| `/clean/vesc/state` | clean_msgs/VescBridgeState | vesc_bridge | 모니터링 | 10 Hz | reliable, depth 1 |
| `/clean/drive/state` | clean_msgs/DriveState | drive_core | 모니터링 | 10 Hz | reliable, depth 1 |
| `/clean/debug/camera/compressed` | sensor_msgs/CompressedImage | camera_node(시험) / drive_core(`debug:=true`) | 뷰어 | 시험: car 30 Hz (OAK MJPEG) / sim 5 Hz, 주행 ≤5 Hz | reliable, depth 1 (기본 QoS 뷰어 호환) |
| `/clean/debug/bev/compressed` | sensor_msgs/CompressedImage | drive_core (`debug:=true`, 구독자 있을 때만 인코딩) | 뷰어 | ≤5 Hz | reliable, depth 1 |

- best-effort 구독자는 reliable 퍼블리셔와 호환된다 → 기존 드라이버·sim 노드를 고치지 않고 depth 1 최신값만 받는다.
- `/commands/motor/brake` 는 쓰지 않는다 (정지 = duty 0, 팀 1112 와 동일).
- 프레임: LiDAR `laser`, BEV `front_axle_bev`. TF 는 발행하지 않는다 (기하는 파라미터로 보유, rviz 용 static TF 는 선택).

### 4.1 메시지 정의 (`clean_msgs`)

```text
# VescBridgeState.msg (3단계 구현본)
std_msgs/Header header
string  state                # RUNNING | ESTOP | DEADMAN | CMD_TIMEOUT
string  reason               # RUNNING 이 아닌 이유 (사람용), RUNNING 이면 ''
bool    armed                # false = /commands/* 를 내지 않음 (duty/servo 는 "보냈을 값")
bool    estop_latched
bool    estop_release_pending  # 해제 요청됨, 데드맨 재입력 대기
bool    deadman_ok
float32 cmd_age_s            # 마지막 /ackermann_cmd 도착 후 (inf = 받은 적 없음)
float32 joy_age_s
float32 cmd_speed_mps        # 수신 원값
float32 cmd_steer_rad
float32 target_speed_mps     # [0, max_speed_mps] 클리핑 후, RUNNING 이 아니면 0
float32 measured_speed_mps   # /sensors/core, stale 이면 NaN
float32 feedback_age_s
string  speed_phase          # STOP | BREAKAWAY | TRACK | COAST | FF_ONLY | LAUNCH_FAIL
float32 duty
float32 servo

# DriveState.msg
std_msgs/Header header
string  mode                 # WAIT_INPUTS | LANE | APPROACH_STOP | STOPPED | TUNNEL | DEGRADED
string  reason               # 마지막 전이 사유
float32 cmd_speed_mps
float32 cmd_steer_rad
float32 policy_speed_mps
float32 policy_steer_rad
float32 lane_confidence
bool    stopline_visible
float32 stopline_distance_m  # 앞바퀴축 기준, 모르면 NaN
bool    stopline_dead_reckoning
string  traffic_light        # NONE | RED | GREEN
float32 traffic_light_conf
float32 traffic_light_age_s
uint8   green_streak
float32 brightness
bool    walls_detected
float32 wall_left_m
float32 wall_right_m
float32 camera_age_s
float32 scan_age_s
float32 loop_ms
float32 loop_ms_p95
float32 tl_infer_ms
string  camera_backend
string  policy_backend
```

## 5. 컴포넌트 명세

### 5.1 `run_clean.sh` / `build_clean.sh`

```text
./run_clean.sh <car|sim> <check|drivers|camera|drive|all|estop|probe|selftest|test|shell|exec> [인자...]
  예) ./run_clean.sh car check             # 격리·프로세스·장치 점검만 (막히는 것이 있으면 exit 2)
      ./run_clean.sh car drivers           # 드라이버 계층, arm:=false (모터 명령 없음)
      ./run_clean.sh sim all arm:=true     # 시뮬레이션에서 실제 명령 허용 (4단계)
      ./run_clean.sh car estop             # 이 터미널에서 키보드 E-Stop
      ./run_clean.sh car probe             # 토픽 주기 + 프로세스별 CPU (10 s)
      ./run_clean.sh car selftest          # vesc_bridge 종단 시험 (전용 도메인 77, 하드웨어 없음)
      ./run_clean.sh car test              # pytest 단위시험
      ./run_clean.sh car shell             # 같은 격리 환경의 대화형 셸 (ros2 topic hz 등)
      ./run_clean.sh car exec <명령...>     # 같은 환경에서 명령 하나 (예: ros2 topic hz /scan)
```

1. `env -i` 로 재실행: `HOME USER LOGNAME TERM LANG DISPLAY XAUTHORITY` 만 유지,
   `PATH=/usr/local/cuda/bin(있으면):/usr/local/bin:/usr/bin:/bin`.
2. `source /opt/ros/humble/setup.bash` → `source ~/clean_ws/install/setup.bash` (미빌드면 중단).
3. `ROS_DOMAIN_ID=${CLEAN_DOMAIN_ID:-42}`, `ROS_LOCALHOST_ONLY=${CLEAN_LOCALHOST_ONLY:-1}`,
   `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`.
4. **격리 검사**: `AMENT_PREFIX_PATH`, `CMAKE_PREFIX_PATH`, `PYTHONPATH`, `LD_LIBRARY_PATH` 의 ROS 항목이 모두
   `/opt/ros/humble` 또는 `~/clean_ws/install` 하위인지 확인한다. 아니면 중단한다.
5. **기존 ROS 프로세스 검사**: `/proc/*/maps` 에 `librcl` 이 올라간 프로세스(rclpy·rclcpp·ros2 CLI 전부)와 cmdline 패턴
   (`ros2`, `--ros-args`, `_node`)으로 찾는다. 각 프로세스의 `ROS_DOMAIN_ID` 는 `/proc/<pid>/environ` 에서 읽어 함께 보여준다.
   - `car`: 허용 = ros2 CLI daemon, 조회용 CLI(`ros2 topic hz/echo/list/info`, `ros2 node list` 등). 그 외가 있으면
     목록 출력 후 `exit 2`. `/dev/ttyACM0` 점유(`fuser`, 열지 않음), depthai 를 올린 프로세스(카메라 대상일 때), OAK USB,
     조이스틱, 192.168.11.x 주소도 확인한다 (모두 수동적: 장치를 열지 않는다).
   - `sim`: 위 + `sim_lidar`, `sim_oak`, `sim_vesc`, `sim_joystick` (**같은 도메인·LOCALHOST_ONLY 일 때만**).
     설정이 다르면 "서로 발견 못 함" 사유와 함께 중단한다.
   - clean_ws 자기 프로세스: 같은 대상을 두 번 띄우는 경우만 막는다 (예: drivers 가 떠 있을 때 drivers 다시 → 중단,
     drivers 옆에 camera / drive → 허용).
   - 도메인 42 의 ros2 daemon 이 다른 환경(예: LOCALHOST_ONLY=0)에서 시작되었으면 shell/exec 대상이 재시작한다
     (안 그러면 `ros2 topic list` 가 엉뚱한 그래프를 보여준다).
   - 우회는 `CLEAN_FORCE=1` (비권장, 경고 출력).
6. `exec ros2 launch clean_bringup <target>.launch.py profile:=<car|sim> ...`
7. 노드 로그는 `ROS_LOG_DIR=~/clean_ws/log/ros` (기존 `~/.ros/log` 와 섞지 않음).

`build_clean.sh <car|sim>`: 같은 `env -i` 환경에서 `/opt/ros/humble` 만 source 한 뒤
`colcon build --base-paths src --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release` 를 실행한다.
`sim` 은 `--packages-skip vesc_driver sllidar_ros2` 를 붙인다(WSL 에 `serial_driver` 없음, 둘 다 sim 에서 미사용).
colcon 사용자 설정은 무시하고(`COLCON_HOME=clean_ws/.colcon`), 빌드 중에는 사용자 site-packages 를 끈다
(`PYTHONNOUSERSITE=1`, colcon 이 pip --user 설치가 아닐 때). 끝에 install/setup.bash 가 연결한 상위 prefix 를 출력한다
(`/opt/ros/humble` 하나여야 함). `--symlink-install` 때문에 `PYTHONPATH` 에 `clean_ws/build/<pkg>` 가 들어가며 격리 검사는 이를 허용한다.

### 5.2 `vesc_bridge` (clean_drivers) - 최소 안전장치

50 Hz 고정 루프. `arm:=true` 이고 정지 상태이면 duty 0 / 서보 중앙을 계속 보낸다 (VESC 쪽 명령 타임아웃 유지).

**속도 → duty** (D2, 팀 1112 계수):

```text
v_ref = clamp(cmd.speed, 0, max_speed_mps)      # 전진 전용: 0 이하 = 정지 (duty 0 즉시, 적분 0)
ff(v) = 0.05·v/0.08                 (v ≤ 0.08)
      = 0.05 + 0.025·(v − 0.08)      (v > 0.08)
e     = v_ref − v_meas               (v_meas = /sensors/core speed[ERPM] / 4614)
duty  = ff(v_ref) + kp·e + I,  kp = 0.03 (e ≥ 0) / 0.24 (e < 0, 과속),  I = clamp(I + 0.024·e·dt, ±0.02)
        (anti-windup: 출력이 한계에 걸렸으면 오차를 줄이는 방향일 때만 적분)
출발   : v_meas < 0.08 ∧ v_ref ≥ 0.10 (정지 후 첫 출발 1 회) → duty 를 0.2/s 로 0.06 까지 올림.
         0.08 m/s 에 닿으면 PI 로 넘김 (적분을 현재 출력에 맞춤). 0.55 s 안에 못 움직이면 LAUNCH_FAIL = duty 0,
         정지 명령(v_ref 0) 또는 정지 상태(데드맨 등) 뒤에 재시도.  (1112 BREAKAWAY / BREAKAWAY_TIMEOUT)
과속   : v_meas − v_ref ≥ 0.12 → duty 0 (COAST), 0.11 아래로 오거나 2 틱 뒤 해제 (1112 overspeed_coast)
피드백 : /sensors/core 가 0.3 s 넘게 없으면 FF_ONLY = ff(v_ref) + I (적분 동결, P 항 없음, 출발 보조 없음)
변화율 : 상승·하강 0.2 /s (정지 사유·정지 명령·COAST 는 즉시 0)
한계   : 0 ≤ duty ≤ 0.09 (= 드라이버 vesc_config.yaml 한계). 음의 duty(후진/역토크)는 만들지 않는다
```

**조향 → 서보** (팀 V14.7 보정, + = 좌):

```text
s     = clamp(δ / max_steer, −1, 1)            max_steer = 28.6° (car) / 30° (sim)
servo = 0.455 − 0.455·s   (s ≥ 0, 좌)
      = 0.455 − 0.485·s   (s < 0, 우)          → [0.0, 0.94]
```

**정지 조건** (위가 우선, 정지 시 duty 0 + 서보 중앙 + 적분 리셋):

| 순위 | 상태 | 조건 | 해제 |
|---|---|---|---|
| 1 | `ESTOP` (래치) | `/estop` True 또는 조이스틱 `estop_button` | `/estop` False 또는 `estop_release_button` **그리고 그 뒤에** 데드맨 재입력(상승 엣지) |
| 2 | `DEADMAN` | `require_deadman` 이고 buttons[8]·[9] 중 하나라도 뗌, `/joy` 0.25 s 무수신, 또는 **시작 후 데드맨이 한 번도 떼어진 적 없음** | 다시 둘 다 누름 |
| 3 | `CMD_TIMEOUT` | `/ackermann_cmd` 를 0.2 s 넘게 못 받음 (도착 시각 기준, 시작 직후 포함) | 새 명령 수신 |
| - | `RUNNING` | 위 조건 없음 | - |

- 시작 직후 데드맨을 이미 누르고 있으면 받아들이지 않는다: vesc_bridge 가 재시작되어도 스스로 다시 달리지 않고,
  조작자가 한 번 떼었다 눌러야 한다.
- 비유한(NaN/inf) 명령은 버린다 (→ 계속되면 CMD_TIMEOUT).
- `arm:=true` 로 Ctrl+C / SIGTERM 종료 시 duty 0 / 서보 중앙을 마지막으로 보낸다. 비정상 종료(크래시, SIGKILL)는 보낼 수 없으므로
  VESC 펌웨어 자체의 명령 타임아웃(VESC Tool → App Settings → General → Timeout, 기본 1000 ms)이 마지막 보호막이다.
  실차 시험 전에 그 값을 확인한다.

`arm:=false` 여도 위 판정과 duty/servo 계산은 그대로 하고, 결과는 `/clean/vesc/state` 로만 낸다.
매핑과 안전 로직은 이렇게 모터 없이 검증한다. 단, 차가 실제로 움직이지 않으므로 `v_meas` 가 0 이면 0.55 s 뒤 `LAUNCH_FAIL`
로 보고된다 (정상).

> **§5.3–5.8 은 이전 초안이다.** 주행부는 §1.1, §1.2 에 맞춰 처음부터 다시 설계했고, 실제 구현은 §11 이다. 참고용으로만 남긴다.

### 5.3 `drive_core` (clean_drive) - 실행 구조

| 실행 주체 | 하는 일 | 주기 |
|---|---|---|
| DepthAI 스레드 (car) | `queue.get()` → 최신 프레임 슬롯 (+ 노출시간 · ISO) | 30 Hz |
| executor 콜백 (그룹 A) | `/scan`, `/sensors/core`, `/estop`, (sim) JPEG → 최신 1개 참조만 저장 | 입력 주기 |
| 제어 타이머 (그룹 B) | (sim: 디코드) → 밝기 → BEV → 카메라 정책 → 스캔 특징 → FSM → 발행 | 20 Hz |
| 신호등 워커 스레드 | 최신 프레임 상단 ROI → 탐지 → 결과(촬영 시각 포함) 게시 | 10 Hz |

`MultiThreadedExecutor(2)` + 콜백 그룹 분리로 센서 콜백이 제어 타이머를 밀지 않게 한다.
`depthai`, `torch`, `tensorrt` 는 해당 백엔드를 고를 때만 지연 import 한다 (WSL 에서 import 오류 없음).

**제어 틱 시간 예산** (목표치, 4단계에서 실측):

| 단계 | 목표 |
|---|---|
| 프레임 획득 (car: 참조 / sim: 축소 JPEG 디코드) | < 0.5 ms / ≈ 3 ms |
| 밝기 V (160×90 부분샘플) | < 0.2 ms |
| BEV remap 100×150 (고정소수점 LUT, 출력 버퍼 재사용) | < 0.3 ms |
| 카메라 정책 (dummy / TensorRT FP16) | < 1 ms / < 5 ms |
| 스캔 특징 + FTG | < 0.5 ms |
| FSM + 발행 | < 0.5 ms |
| **합계** | **< 10 ms (예산 50 ms)** |

신선도: `camera_age > 0.2 s` 이면 LANE 계열 모드에서 `DEGRADED`(정지), `scan_age > 0.2 s` 이면 TUNNEL 에서 `DEGRADED`.

### 5.4 카메라 소스와 BEV

- **DepthAISource (car)**: ColorCamera 1080P → `setIspScale(1, 3)` = 640×360, preview BGR interleaved, 30 fps.
  호스트 측 리사이즈·색변환 없음. 단독 시험(`camera_node`)에서는 온디바이스 MJPEG 를 그대로 발행해 Jetson CPU 를 쓰지 않는다.
  ISP 배율이 1920×1080 을 정확히 640×360 으로 줄이지 않으면(잘림) 시작을 거부한다 (BEV 보정이 무효가 되므로).
- **방향 (`orientation`)**: 기본 `AUTO` = 장치 기본값 = depthai_ros_driver 기본값. 팀 영상은 depthai_ros_driver 로 기록되었고
  sim/BEV 문서가 "이미 장치에서 180° 회전된 영상" 이라고 하므로 AUTO 가 같은 방향일 것으로 본다. 확인 방법: 실차에서
  `./run_clean.sh car camera snapshot:=true` 의 PNG 와 `tools/bag_frame.py <팀 bag>` 의 PNG 를 나란히 비교.
  다르면 `orientation:=ROTATE_180_DEG` (또는 NORMAL) 로 바꾼다.
- **RosCompressedSource (sim)**: `cv2.imdecode(..., IMREAD_REDUCED_COLOR_2)` 로 1280×720 JPEG 를 바로 640×360 으로 디코드한다.
  전체 디코드 + 리사이즈보다 싸고, 픽셀 관계가 OAK ISP 와 같다.
- **BEV 행렬**: `H_640 = H_1280 · [[2,0,0.5],[0,2,0.5],[0,0,1]]`.
  원본은 `bev_3m_20261112/bev_config.json` (calibration_sha256 `74bd5922…`)이며 값과 해시를 `bev_calibration.yaml` 에 복사해 둔다.

```text
H_640x360 = [[-9.470958888449e-05,  3.711136865922e-04, -6.936307171157e-01],
             [ 1.391066833877e-03, -1.119602169637e-05, -4.449889048465e-01],
             [ 1.445227562231e-04, -7.042430709913e-03,  1.000000000000e+00]]
```

- **BEV 격자**: 앞바퀴축 기준 x 0–3 m, y ±1 m, 50 px/m → 100×150 (W×H). `col = 50·(1 − y)`, `row = 50·(3 − x)` (1112 `bev.py` 와 같은 규약).
- **실측 기하** (2026-11-25 계산):

| 항목 | 값 |
|---|---|
| 유효 셀 | 74.8 % (나머지는 화각 밖 → valid_mask 0) |
| 근거리 사각 | 앞바퀴축 0.40 m 미만은 보이지 않음 (이미지 최하단 행 = 0.399 m) |
| 지평선 (640×360) | v ≈ 149 (좌 142 / 우 155, 약 1.2° 롤) |
| 이미지 1 행당 지면 | 1 m: 1.2 cm, 2 m: 4.5 cm, 3 m: 9.9 cm |
| 좌우 시야 (y) | 0.5 m: −0.38..+0.36 m, 1 m: −0.75..+0.66 m, 2 m: −1.57..+1.20 m |

  → 정지선을 믿을 수 있는 구간은 약 0.4–2.5 m. 0.4 m 안쪽은 추측항법으로 이어간다 (§5.7).
- **구현**: 초기화 때 역행렬로 맵을 만들고 `cv2.convertMaps` 로 CV_16SC2 고정소수점 맵을 만든 뒤 `cv2.remap(dst=재사용 버퍼)` 를 쓴다.
  torch 백엔드는 같은 맵으로 정규화 grid 를 만들어 `F.grid_sample` 을 GPU 에서 돌린다. 프레임은 GPU 에 한 번 올리고 BEV·신호등 ROI·정책 입력을
  GPU 에서 만든다.

### 5.5 신호등 (비동기)

- ROI: 640×360 원본의 상단 (기본 정규화 `[0.0, 0.0, 1.0, 0.42]` = 지평선 위). 파라미터로 조정한다.
- 백엔드: `hsv` (기본, OpenCV 벡터 연산, sim 용) / `onnx` (cv2.dnn CPU) / `tensorrt` (FP16 엔진). `traffic_light.py` 의 같은 인터페이스를 쓴다.
- 출력: `state ∈ {NONE, RED, GREEN}`, `conf`, `stamp`(프레임 촬영 시각), `infer_ms`.
- 워커는 10 Hz 목표로 돌고, 이미 처리한 프레임은 다시 처리하지 않는다. 결과가 0.5 s 보다 오래되면 NONE 으로 본다.
- 디바운스: RED 판정은 연속 2 회, GREEN 복귀는 연속 4 회 (`green_debounce_frames`, 3–5).

### 5.6 카메라 주행 정책 (모델 계약)

`models/<name>.spec.yaml` 이 입출력을 정의하므로 백엔드를 바꿔도 코드는 그대로다.

```yaml
kind: camera_policy
backend: tensorrt            # dummy | heuristic | torch | onnx | tensorrt
file: camera_policy_fp16.engine
inputs:
  bev:   {shape: [1, 3, 150, 100], dtype: float16, color: rgb, scale: 0.00392156862745098,
          mean: [0.0, 0.0, 0.0], std: [1.0, 1.0, 1.0]}
  speed: {shape: [1, 1], dtype: float32}
recurrent:                   # LSTM 상태는 래퍼가 보관하고 reset() 으로 지움
  h: {shape: [1, 1, 128], dtype: float32}
  c: {shape: [1, 1, 128], dtype: float32}
outputs:
  steer_rad:     [1, 1]
  speed_mps:     [1, 1]
  lane_conf:     [1, 1]
  stopline_prob: [1, 1]
  stopline_row:  [1, 1]      # BEV 행 0..1 (0 = 3 m, 1 = 0 m)
```

- `reset()`: 모드 전환, E-Stop, 정지 후 출발 때 LSTM 상태를 지운다.
- `step(bev, valid_mask, speed) -> PolicyOut(steer_rad, speed_mps, lane_conf, stopline_visible, stopline_row)`.
- `dummy`: 상수 출력 (배관 검증용). `heuristic`: BEV 흰 차선 열 히스토그램 + 가로선(정지선) 검출 (NumPy 벡터화).
  sim 종단 시험용 대체품이며 학습 모델이 아니다.
- `torch`: TorchScript (CUDA 있으면 GPU). `tensorrt`: 직렬화 엔진 (FP16). `onnx`: CPU 검증용 (선택).

### 5.7 FSM (`fsm.py`)

| 모드 | 조향 | 속도 | 진입 | 탈출 |
|---|---|---|---|---|
| `WAIT_INPUTS` | 0 | 0 | 시작, E-Stop 후 | 현재 모드에 필요한 입력이 모두 신선 |
| `LANE` | 카메라 정책 | 카메라 정책 | 기본 | 아래 조건 |
| `APPROACH_STOP` | 카메라 정책 (유지) | `min(v_policy, clamp(k·(d − d_margin), v_creep, v_policy))` | LANE 에서 RED(2 연속) ∧ 정지선 보임 | `d ≤ d_margin` → STOPPED, GREEN 4 연속 → LANE |
| `STOPPED` | 카메라 정책 | 0 | `d ≤ d_margin` | GREEN 4 연속 → LANE (LSTM reset) |
| `TUNNEL` | LiDAR 정책 | LiDAR 정책 | 어두움 ∧ 양측 벽, 5 프레임 연속 | 밝음 ∧ lane_conf ≥ 0.6 이 10 프레임 연속, 최소 체류 1.0 s |
| `DEGRADED` | 0 | 0 | 현재 모드에 필요한 센서 stale | 센서 회복 → 이전 모드 |

- 정지 거리 d (앞바퀴축 기준): 정지선이 보이면 `d = 3.0·(1 − stopline_row)`. 0.40 m 안쪽으로 들어가 사라지면
  `d ← d_last − ∫v dt` 로 이어간다 (v: `/sensors/core` 가 신선하면 측정값, 아니면 명령값). `DriveState.stopline_dead_reckoning = true`.
- 기본값: `d_margin = 0.25 m`, `d_slow = 1.5 m` (`k = v_policy/(d_slow − d_margin)`), `v_creep = 0.15 m/s`
  (정지선 앞에서 출발 마찰로 멈춰버리지 않게).
- RED 가 사라져도(NONE) 정지는 유지한다. 출발은 GREEN 이 확인될 때만 허용한다 (안전 측).
- `APPROACH_STOP` / `STOPPED` 중에는 터널 전환을 보류한다.

### 5.8 터널 모드와 LiDAR 정책

- **밝기**: 640×360 → `[::4, ::4]` 부분샘플 → `V = max(B,G,R)` → 평균 (ROI 하단 2/3, 파라미터).
  실차는 DepthAI 프레임의 노출시간·ISO 로 `V / (exposure·ISO)` 정규화 지표도 쓸 수 있다 (`brightness_mode: v_mean | exposure_normalized`).
  자동노출이 어둠을 보상하면 V 평균만으로는 둔감할 수 있기 때문이다.
- **벽 감지**: 차량 기준 각 `θ = θ_raw + π` (`scan_yaw_deg: 180`, raw 0 = 후방). 좌 60°–120°, 우 −120°–−60° 에서 측방거리
  `|r·sin θ|` 의 20 퍼센타일을 쓴다. 양쪽 모두 0.10–0.90 m 이고 유효 샘플이 50 % 이상이면 `walls = true`.
- **히스테리시스**: 진입 `V < 45` ∧ walls 가 5 프레임(0.25 s) 연속. 탈출 `V > 70` ∧ `lane_conf ≥ 0.6` 이 10 프레임(0.5 s) 연속.
  최소 체류 1.0 s. 임계값은 실제 트랙에서 다시 맞춘다.
- **LiDAR 정책 인터페이스**: `LidarPolicy.step(features, speed) -> (steer_rad, speed_mps)`. 구현은 `ftg` (기본), `mlp`, `cnn1d` 이며
  `backends.py` 를 공유한다.
- **FTG (Python for 문 없음)**:
  1. 사전계산 인덱스로 `np.minimum.reduceat` 를 써서 1° bin (±100°, 201 bin) 으로 만든다. 샘플 수가 달라지면(1620 / 2160) 인덱스만 다시 만든다.
  2. 최근접점 주변을 버블 마스크(브로드캐스트)로 지운다.
  3. `np.diff` 로 gap 런을 뽑아 최장 gap 을 고른다.
  4. gap 안 목표각 α 로 조향 `δ = atan(2L·sin α / L_d)` 를 낸다.
  5. 속도는 전방 최소거리를 `np.interp` 로 보간한다.

## 6. 프로파일 차이

| 항목 | `car` | `sim` |
|---|---|---|
| 카메라 | `depthai` (프로세스 내) | `ros_compressed` (`/oak/rgb/image_raw/compressed`) |
| LiDAR | third_party `sllidar_ros2`: T1, UDP 192.168.11.2:8089, Sensitivity, `scan_frequency 30`, frame `laser` | 기존 `sim_lidar` + `sim_sensors_clean.yaml` (30 Hz, 2160 샘플로 실차와 같게) |
| VESC | third_party `vesc_driver`: /dev/ttyACM0, duty ±0.09, servo 0–0.95 | 기존 `sim_vesc` |
| 조이스틱 | `joy_node` (autorepeat 50 Hz) | 기존 `sim_joystick` (Q+E = buttons 8+9) |
| `max_steer_deg` | 28.6 (confirmed.yaml) | 30.0 (sim_vesc 역변환 기준) |
| `max_speed_mps` | 1.1 (학습데이터의 가장 빠른 속도. 첫 시험은 0.5 권장) | 1.1 |
| `require_deadman` / `arm` 기본 | true / false | true / false |
| 추론 백엔드 기본 | tensorrt → torch → dummy 자동 선택 | heuristic / dummy (WSL GPU 없음) |
| sim 오버라이드 (`sim_sensors_clean.yaml`) | - | `sim_oak.nn_enable: false` (미사용 UNet CPU 절약), `sim_oak.publish_raw_image: false`, `sim_lidar.publish_rate_hz: 30`, `default_scan_rate_hz: 30`, `samples: 2160`, `latency_sec: 0.0336` (원본과 이 6 개만 다름, 검사함) |

## 7. 쓰지 않는 기존 구성요소

- `hybrid_drive_control` (supervisor / controller / planner, AEB) - 계수만 참조 (D2)
- `ackermann_mux`, `joy_teleop`, `vesc_ackermann` (ackermann_to_vesc, vesc_to_odom), `throttle_interpolator`, `urg_node`, `f1tenth_stack` bringup
- `depthai_ros_driver`, `lane_detection` 패키지 (카메라는 프로세스 내 DepthAI)
- `f1tenth_stack/config/vesc.yaml` (팀 보정이 아닌 F1TENTH 기본값)

## 8. 검증 계획

3단계 - 준비 (어느 기계에서나, 하드웨어 불필요):

```bash
tools/import_third_party.sh [--force]                # Jetson 에서는 --force 로 Jetson 원본을 다시 복사
./build_clean.sh car                                  # WSL: ./build_clean.sh sim
./run_clean.sh car test                               # pytest 31 개
./run_clean.sh car selftest                           # vesc_bridge 종단 시험 25 항목 (도메인 77, 모터 명령이 실차에 닿지 않음)
./run_clean.sh car check                              # exit 0 이어야 함
```

3단계 - 드라이버 (모터 명령 없음, arm:=false):

```bash
./run_clean.sh car drivers                            # 터미널 1
./run_clean.sh car shell                              # 터미널 2
  ros2 node list                                      # /joy_node /sllidar_node /vesc_bridge /vesc_driver_node 만
  ros2 topic hz /scan                                 # 30 ± 1 Hz
  ros2 topic hz /sensors/core                         # 기록(8월 bag)은 5–7 Hz 불규칙, 드라이버 수정 후 값 확인
  ros2 topic hz /joy                                  # ≈ 46 Hz (autorepeat 50)
  ros2 topic info -v /commands/motor/duty_cycle       # Publisher count: 0  (Subscription count: 1 = vesc_driver_node)
  ros2 topic echo --once /clean/vesc/state            # armed: false. 데드맨(8+9)을 뗐다 누르면 DEADMAN → CMD_TIMEOUT
  exit
./run_clean.sh car probe                              # 토픽 표 + 프로세스별 CPU (10 s)
htop -p $(pgrep -d, -f 'sllidar_node|vesc_driver_node|joy_node|vesc_bridge')
tegrastats --interval 1000                            # Jetson 전체 CPU / GPU / RAM
```

3단계 - 카메라 단독 (drivers 와 함께 띄워도 됨):

```bash
./run_clean.sh car camera snapshot:=true             # 640x360 @30, 온디바이스 MJPEG, 2 s 뒤 PNG 1 장
./run_clean.sh car exec ros2 topic hz /clean/debug/camera/compressed   # 30 ± 1 Hz
htop -p $(pgrep -d, -f camera_node)                   # 목표 < 10 %
./run_clean.sh car exec python3 tools/bag_frame.py <팀 bag 디렉토리>  # 방향 비교용 기준 PNG (log/)
```

3단계 - 모터 명령 시험 (바퀴를 띄운 상태에서만, VESC 펌웨어 timeout 확인 후):

```bash
./run_clean.sh car drivers arm:=true max_speed_mps:=0.5
./run_clean.sh car estop                              # 별도 터미널: SPACE = 정지
./run_clean.sh car exec ros2 topic pub -r 20 /ackermann_cmd ackermann_msgs/msg/AckermannDriveStamped \
    "{drive: {speed: 0.0, steering_angle: 0.2}}"      # 데드맨 누른 동안 서보만 좌로 (속도 0)
#   speed: 0.3 으로 바꾸면 바퀴 회전. Ctrl+C 로 pub 을 끊으면 0.2 s 안에 duty 0 (CMD_TIMEOUT)
```

3단계 - 시뮬레이션 (WSL):

```bash
tools/sim_up.sh receiver      # 터미널 1 (Unity 브리지, ROS 없음)
tools/sim_up.sh nodes         # 터미널 2 (기존 sim 노드, 도메인 42)
# Unity: Connect
./run_clean.sh sim drivers    # 터미널 3
./run_clean.sh sim camera     # 터미널 4 (선택)
./run_clean.sh sim probe      # 터미널 5
```

4단계 - 주행 파이프라인 (sim 먼저):

```bash
./run_clean.sh sim all arm:=true
ros2 topic hz /ackermann_cmd                          # 20 ± 0.5 Hz
ros2 topic echo /clean/drive/state --field loop_ms_p95   # 목표 < 15 ms
htop -p $(pgrep -d, -f 'drive_core|vesc_bridge')      # 목표 drive_core < 60 % (1 코어, CPU 경로)
```

ROS 없는 단위시험 (`vesc_math`, `safety`, `fsm`, `scan_features`, `bev`, 정책 래퍼): `./run_clean.sh <p> test`
(= `python3 -m pytest src/clean_drivers/test [src/clean_drive/test]`).

## 9. 미확정 항목 (Jetson 진단 결과 필요)

| 항목 | 영향 | 기본 가정 |
|---|---|---|
| 보드 / JetPack (`diag_readonly.sh` 1-1) | 백엔드, 성능 목표 | **확인 2026-11-30: Orin Nano Super, JetPack 6.2.3, Python 3.10** |
| `serial_driver` 설치 여부 (4-4) | `vesc_driver` 빌드 | 설치됨 (팀 f1tenth_ws 가 빌드되어 있으므로) |
| Python `depthai` 버전 (1-3) | DepthAISource API | **확인: 2.33.0.0, `DepthAISource` 로 30 Hz 수신** |
| torch / TensorRT 버전 (1-3) | 추론 백엔드 기본값 | JetPack 기본 TensorRT |
| sllidar 소스 | third_party 복사 원본 | Jetson `~/sllidar_frequency_20261109` (1112 가 실제 사용), 없으면 f1tenth_ws 사본 (30 Hz 고정) |
| 조이스틱 모델 · 버튼 번호 (4-5) | E-Stop 버튼 할당 | 데드맨 8+9 (팀 설정), E-Stop 버튼은 `ros2 topic echo /joy` 로 확인 후 지정 |
| 온디바이스 방향(`orientation: AUTO`)이 팀 영상과 같은지 | BEV 보정 유효성 | **다름 (확인 2026-11-30)**: 카메라가 거꾸로 달려 있어 `ROTATE_180_DEG` 여야 한다. `car.yaml` 에 반영 |
| Unity 장면에 신호등 · 정지선 · 터널이 있는지 | 4단계 sim 시험 범위 | 없으면 해당 FSM 경로는 단위시험 + 실차로 검증 |
| DepthAI 실제 API 동작 (WSL 은 스텁으로 코드 경로만 확인) | 카메라 | depthai 2.x, 팀 camera_node 와 같은 호출 |
| VESC 펌웨어 명령 타임아웃 값 | vesc_bridge 비정상 종료 시 정지 | VESC Tool 기본 1000 ms |
| Jetson 에서 vesc_bridge CPU (rclpy) | 드라이버 CPU 목표 < 5 % | WSL 6–13 % → Jetson 은 더 높을 것. 넘으면 C++ 이식 (§10) |

## 10. 3단계 구현 기록 (2026-11-25, WSL 에서 검증)

### 10.1 시험 결과

| 시험 | 결과 |
|---|---|
| `./run_clean.sh sim test` (pytest) | 31 / 31 통과 (vesc_math 18 - 파라미터화 포함, safety 10, JPEG 축소 디코드 3) |
| `./run_clean.sh sim selftest` (도메인 77) | 25 / 25 통과 + CPU 정보 1 줄. 명령 끊김 → duty 0: 210 ms, 데드맨 뗌 → 17 ms, `/estop` → 19 ms, `/joy` 끊김 → 271 ms, Ctrl+C → 마지막 duty 0 / 서보 0.455, arm:=false → `/commands/*` 퍼블리셔 0 |
| 프로세스 검사 | 다른 도메인의 sim 노드, 중복 drivers, 외부 rclpy 노드(명령줄이 ROS 처럼 보이지 않아도 librcl 로 잡음) → exit 2 확인. 다른 환경에서 시작된 daemon → 재시작 확인 |
| 설정 검사 | `car_vesc_driver.yaml` = 팀 `vesc_config.yaml` 값 동일. car/sim vesc_bridge 차이는 `max_steer_deg` 하나. `sim_sensors_clean.yaml` 은 원본과 6 개 키만 다름 |
| DepthAISource / camera_node(car) | depthai 스텁으로 코드 경로만 확인 (파이프라인 호출 순서, 스레드 종료, 640x480 등 잘린 해상도 거부). 실제 API 는 Jetson 에서 |

sim 통합 (기존 sim 노드 도메인 42 + 팀 bag `drive30s_20260826_193809` 사본 재생으로 Unity 대신 실제 센서 데이터, `./run_clean.sh sim probe`):

| 토픽 | 측정 | 프로세스 | CPU (WSL, 1 코어 기준) |
|---|---|---|---|
| `/scan` (2160 샘플) | 29.97 Hz | vesc_bridge (arm:=false) | 5.4 % |
| `/joy` (sim_joystick, 기록 간격 재생) | 43.8 Hz (`ros2 topic hz`) | camera_node (sim: 20 Hz 디코드 + 5 Hz 재인코드) | 13.7 % (디코드 p50 3–5 ms) |
| `/sensors/core` (8월 bag) | 4.1–4.7 Hz, 최대 간격 0.97 s | 기존 sim 노드 4 개 (Unity 없이 대기만) | 합 26 % |
| `/oak/rgb/image_raw/compressed` | 29.95 Hz, 199 KB | | |
| `/clean/vesc/state` | 10.00 Hz | | |
| `/clean/debug/camera/compressed` | 4.5 Hz (목표 5) | | |
| `/commands/motor/duty_cycle` | Publisher 0 / Subscription 1 (sim_vesc) | | |

### 10.2 구현 중 확인·결정한 것

- **sim_vesc 저속 오차 (sim 한계)**: sim_vesc 는 duty→속도가 선형(13 m/s per duty)이고 마찰 오프셋이 없다. 팀 피드포워드는 실차 마찰
  (0.08 m/s 에 duty 0.05)을 포함하므로 sim 에서는 저속이 목표보다 빠르게 수렴한다: 0.15 → 0.214, 0.30 → 0.339, 0.60 → 0.606,
  1.00 → 1.000 m/s (30 s, 적분 한계 0.02 에 걸림). 피드포워드가 맞는 차(보정 가정)에서는 0.02 m/s 안으로 수렴한다 (단위시험 둘 다).
  sim 에도 실차 계수를 그대로 쓴다 (실차에 올라갈 값으로 시험). 4단계 정지선 접근(크리프 0.15 m/s)을 sim 에서 볼 때 이 차이를 감안한다.
- **vesc_bridge CPU**: rclpy(Humble) 자체가 50 Hz 빈 타이머에 3.5 %, 발행 2 개 추가 시 4.7 % (WSL). 브리지 단독 6.2 %,
  `/joy`·`/sensors/core` 50 Hz 입력 시 10–13 %. 대부분 Python 실행기 오버헤드다. Jetson 실측 후 목표(< 5 %)를 넘으면
  같은 로직의 C++(rclcpp) 노드로 바꾼다 (`bridge_selftest.py` 는 블랙박스 시험이라 그대로 검증에 쓴다).
- **로거 제약**: rclpy 는 같은 호출 위치에서 로그 심각도를 바꾸면 예외를 낸다. 첫 E-Stop 전이에서 브리지가 죽던 결함을 selftest 가
  찾아 고쳤다 (심각도별 호출 위치 분리). 죽을 때도 `finally` 에서 duty 0 은 나갔다.
- **QoS**: 안전 입력(`/ackermann_cmd`, `/estop`, `/joy`, `/sensors/core`) 구독은 모두 best-effort depth 1 → 어떤 퍼블리셔 QoS 와도 연결된다.
  `/estop` 은 transient_local 대신 True 2 Hz 재발행으로 늦게 뜬 구독자를 덮는다. 디버그 영상은 reliable depth 1 (기본 QoS 뷰어 호환).
- **bag 접근**: `bag_frame.py` 는 SQLite `mode=ro&immutable=1` 로 연다 (실행 전후 원본 mtime·크기 동일, 새 파일 없음 확인).
  `ros2 bag play` 시험은 scratchpad 사본으로 했다.
- **기존 저장소 메타데이터**: 2026-11-25 12:27–12:28 의 읽기 전용 확인 중 `git status` 가 원본 저장소 2 곳(vesc, sllidar_ros2)의
  `.git/index`(파일 상태 캐시)를 갱신했다. 소스·커밋·작업 트리는 바뀌지 않았다. 이후 모든 git 호출은 `GIT_OPTIONAL_LOCKS=0`
  (`import_third_party.sh`) 으로 인덱스를 쓰지 않는다.
- **third_party**: WSL 사본은 WSL 원본(`~/project/F1tenth/f1tenth_ws`)에서 복사했다 (124 파일, 팀 로컬 수정 포함:
  `vesc_driver/params/vesc_config.yaml`, `vesc_driver/src/vesc_interface.cpp`, `sllidar_ros2/src/sllidar_node.cpp`).
  Jetson 에서는 `tools/import_third_party.sh --force` 로 Jetson 원본(`~/sllidar_frequency_20261109` 우선)을 다시 복사한다.

## 11. 4단계 구현 기록 (2026-11-30, WSL 에서 검증)

이전 초안(§5.3–5.8: BEV, FSM, 터널 모드, 20 Hz)을 버리고, 시뮬레이션에서 학습·평가한 주행정책을 그대로 싣는 노드로 만들었다.
세부와 실측값은 `src/clean_drive/clean_drive/drive_core/README.md`, 보드 이식은 `docs/JETSON_PORTING.md`.

### 11.1 구조

```text
 OAK-D Lite ──(DepthAI 스레드, 640x360 BGR 30 fps, ROS 아님)──┐
 sllidar_node ──/scan 30 Hz───────────(틱에서 최신 1개)──────┤
 vesc_driver  ──/sensors/core 50 Hz───(틱에서 최신 1개)──────┼─> drive_core 10 Hz ──/ackermann_cmd──> vesc_bridge ──> VESC
 vesc_bridge  ──/clean/vesc/state 10 Hz (DEADMAN / ESTOP)────┘        └──/clean/drive/state 2 Hz──> tools/drive_watch.py
```

| 결정 | 내용 | 근거 |
|---|---|---|
| 판단 주기 10 Hz | 모델이 10 Hz 샘플로 학습했다 (GRU 한 스텝 = 0.1 s). `vesc_bridge` 의 명령 타임아웃 0.2 s 는 그대로 | 재생 시험에서 명령 간격 최대 110 ms, `CMD_TIMEOUT` 0 |
| 모델은 파일 | `models/<이름>/` 의 `spec.yaml` + ONNX. 코드에 모델별 숫자 없음, 선택은 YAML / `model:=` | §1.1-3 |
| 추론은 ONNX Runtime | 차에 PyTorch·학습 코드 불필요. `clean_ws/pydeps` 에만 설치 (시스템 numpy 그대로) | 원본 코드와 1,216 스텝 대조: 조향 차이 최대 0.00005° |
| 센서 토픽은 콜백 없이 틱에서 꺼냄 | 큐 1 구독 + 돌리지 않는 보조 노드 `drive_core_inputs` | CPU 4.6 % → 1.0 % (§1.2-1, 2) |
| 모드는 6개 | `WAIT_INPUTS`, `HOLD`, `STALE`, `DRIVE`, `RED_STOP`, `FAULT`. 순수 로직 `decide.py` | §1.1-1 |
| 사람이 잡으면 기억을 비움 | `vesc_bridge` 가 `DEADMAN`/`ESTOP` 이면 `HOLD`, 풀리면 빈 GRU 상태로 시작 | 학습·평가가 모두 빈 기억으로 출발 |
| 매 틱 명령 발행 | 서 있을 때도 속도 0 을 보냄 | `CMD_TIMEOUT` 이 "노드가 늦거나 죽음" 하나만 뜻하게 |
| 속도 상한은 `vesc_bridge` 에만 | `max_speed_mps` | 중복 금지 (§1.1-2) |
| 영상은 학습 샘플과 같은 처리 | 640×360 → 2×2 평균 → 320×180 → JPEG 90 왕복 | 왕복을 빼면 조향 0.1 ~ 0.6° 변화 |

### 11.2 토픽 (§4 표에 더해지거나 달라진 것)

| 토픽 | 타입 | 발행 | 구독 | 주기 |
|---|---|---|---|---|
| `/ackermann_cmd` | AckermannDriveStamped | drive_core | vesc_bridge | 10 Hz (§4 의 20 Hz 는 이전 초안) |
| `/clean/drive/state` | clean_msgs/DriveState (§4.1 의 정의는 이전 초안, 지금 것은 `src/clean_msgs/msg/DriveState.msg`) | drive_core | drive_watch | 2 Hz |
| `/scan`, `/sensors/core`, `/clean/vesc/state` | — | — | drive_core_inputs (틱에서 꺼냄) | 10 Hz 로 사용 |

### 11.3 시험 결과 (PC: i7-14700HX, WSL2)

| 시험 | 결과 |
|---|---|
| `./run_clean.sh sim test` | 94 / 94 (기존 62 + drive_core 32: 입력 변환, 스캔의 차체 방향, 모드 판단, 시간 집계, 기록, 모델의 기록 답 대조) |
| 모델 변환 대조 (`tools/model_export`) | 두 모델 모두 기록 주행 4개 1,216 스텝에서 원본 학습 코드와 일치 (빨간불 판정 불일치 0) |
| `./run_clean.sh sim bench` | `p_core_no_distill` 한 스텝 4.7 ms (95 %: 6.1), 예산 30 ms 의 20 %. `resnet18__flip_color` 37 ms (CPU 1 스레드, 예산 초과) |
| `tools/drive_replay.sh` (기록 주행을 토픽으로 재생) | 명령 680개, 늦은 틱 0, 선생님과 조향 차이 평균 0.99°, 빨간불 22/22 정지, 입력이 끊기면 `STALE` + 속도 0 |
| 실차 파라미터 + depthai 를 흉내 낸 모듈 | OAK 경로의 호출 순서와 30 fps 수신 확인, `drive_core` CPU 4.8 % |
| 감시 도구 비용 | `drive_watch.py` 0.4 ~ 0.5 %, `perf_probe.py` 5.7 %, `ros2 topic echo /scan` 10.4 % |

실차 기록(2026-11-25)에 모델을 개루프로 돌린 결과와 거기서 나온 조치(스캔의 차체 방향, 주행 기록 기능)는 `docs/JETSON_PORTING.md` 9번.

하지 못한 것: Unity 폐루프(작업 때 Unity 가 꺼져 있었다 → `tools/drive_sim_test.sh`), Jetson 실측, 실제 OAK, GPU 실행, 실제 빨간 신호등에 대한 가드의 반응.

## 12. 시뮬레이션 노드 이식 기록 (2026-12-02, WSL + Unity 6.6 에서 검증)

그때까지 시뮬레이션은 기존 `~/project/F1tenth` 의 수신부(`sim_bridge/receiver.py`)와 센서 노드
(`f1tenth_sim_sensors`, `f1tenth_sim_joystick`)를 그대로 실행했다. 이것들을 `clean_sim` 으로 옮기고 §1.1, §1.2 에
맞게 고쳤다. 지금 시뮬레이션은 이 워크스페이스 밖의 코드를 쓰지 않는다. 기존 폴더는 손대지 않았다.

### 12.1 구조

| 폴더 (`src/clean_sim/clean_sim/`) | 무엇 | 기존 코드에서 |
|---|---|---|
| `unity_link/` | 수신부와 노드가 같이 쓰는 소켓 규약, 지연·주기 재현 (노드 아님) | `ipc.py`, `common.py` 를 줄여 옮김. `unity_vesc/frame_link.py` 도 여기로 합침 |
| `receiver/` | Unity 가 접속하는 Socket.IO 서버 (ROS 없음) | `receiver.py`, `sensor_relay.py`, `joystick_relay.py` |
| `sim_lidar/` | `/scan` | `lidar_node.py`, `lidar_model.py` (계산 파일은 그대로) |
| `sim_oak/` | `/oak/rgb/image_raw/compressed`, 선택으로 `/oak/imu/data` | `oak_node.py` 를 새로 짧게 씀 |
| `sim_joystick/` | `/joy` | `node.py`, `input_state.py` (계산 파일은 그대로) |
| `lane_unet/` | 보존하는 실험 코드 (노드 아님, 실행되지 않음) | `lane_unet.py` 와 모델 그대로 |

옮기지 않은 것: `sim_vesc` (`unity_vesc` 가 대신한다), 가상 OAK 카메라(호모그래피 재투영), 압축 안 한 영상,
카메라 정보 토픽, 좌표 변환. 이 워크스페이스에 그것을 읽는 노드가 없다.

### 12.2 규칙에 맞추며 바꾼 것

| 규칙 | 기존 | 지금 |
|---|---|---|
| 핫 패스에 JSON 없음, 디코드 한 번 (§1.2-1, 4) | 수신부가 영상(base64)과 스캔을 매번 JSON 으로 다시 싸서 넘김. `sim_oak` 는 영상을 풀고 다시 JPEG 로 압축 | 큰 데이터는 JSON 한 줄 뒤에 바이트로 붙여 넘긴다. `sim_oak` 는 영상을 풀지 않는다 |
| 주기 고정, 일의 양 고정 (§1.2-3) | 노드마다 200 Hz 폴링 타이머 + 센서 시계 타이머 (+ `sim_oak` 는 작업 스레드 풀) | 노드마다 타이머 하나(센서 자체의 시계). 그 틱에서 소켓을 읽는다 |
| 노드 하나 = 폴더 하나 (§1.1-1) | 한 패키지에 파일이 평평하게, `oak_node.py` 494 줄 | 폴더별 `node.py`(배선) + ROS 없는 파일 + `README.md` |
| 중복 금지 (§1.1-2) | 소켓 코드가 기존 패키지와 `unity_vesc` 에 따로 | `unity_link/` 한 곳 |
| 시험은 폴더 이름을 따름 (§1.1-4) | `test_models.py` 하나 | `test/<폴더>/` (clean_sim 56 개) |

### 12.3 시험 결과 (PC: i7-14700HX, WSL2, Unity 6.6 초당 약 21 메시지, 차는 출발 자리에 정지)

| | 기존 노드 | 옮긴 노드 |
|---|---|---|
| `/scan` | 21.6 Hz, 도착 시 36.8 ms 지남 | 21.5 Hz, 34.5 ms. 값은 2160 개 전부 같음 (헤더, 세기 포함) |
| 영상 | 19.5 Hz, 65.2 ms | 19.2 Hz, 65.2 ms. 화소 차이 평균 0.13/255 (다시 압축하지 않아서 생긴 차이, 모델 크기 320×180 에서는 0.08) |
| `/joy` | 34.9 Hz | 43.7 Hz (기록된 실차 간격의 평균은 46.5 Hz), 값 같음 |
| `/sensors/core` | 50.0 Hz | 50.0 Hz |
| CPU (코어 하나의 %) | `sim_oak` 23.2, `sim_lidar` 10.6, `sim_joystick` 3.2, 수신부 3.0 | 2.2, 3.8, 2.2, 3.0 |

교사 주행 한 바퀴(`tools/teach/teach_drive.sh`): 통과. 64 초, 34.8 m, 판단 10.0 회/초, 충돌 0,
판단 시점에 영상 25 ms·스캔 26 ms 지남. 단위시험 120 개 통과.

`unity_vesc` 는 그대로다 (CPU 13~15 %, 200 Hz 폴링). 다음에 같은 방식으로 줄일 수 있다.
