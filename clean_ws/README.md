# clean_ws — 독립 주행 스택 (Jetson 실차 / WSL 시뮬레이션)

1/10 RC카(OAK-D Lite + SLLIDAR T1 + VESC)를 위한 ROS 2 Humble 스택. 기존 워크스페이스·`~/.bashrc`·systemd 와 섞이지 않게
`/opt/ros/humble` 과 이 폴더만 쓴다. **지금의 노드·토픽 구조도는 [structure_now.tldr](structure_now.tldr)**
(VS Code tldraw 확장으로 연다. 구조가 바뀌면 같이 고친다). 설계와 시험 결과는 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
실차에서 재야 할 보정 데이터는 [docs/SIM_REAL_CALIBRATION.md](docs/SIM_REAL_CALIBRATION.md),
**보드에 옮기는 순서와 주행 중 점검표는 [docs/JETSON_PORTING.md](docs/JETSON_PORTING.md).**

시뮬레이션 개발환경은 외장 SSD 의 `SIMULATION` 폴더에 있다 (2026-11-27 부터, 사용법은 그 폴더의 `README.md`):
이 워크스페이스는 WSL 배포판 `SIMULATION` 의 `~/clean_ws`, Unity 프로젝트는 `/sim/AutoDRIVE`, 실측 기록은 `/sim/DATA`
(`~/project/data`, `~/project/record`, `~/project/data_processed` 는 그리로 가는 링크). `/sim` 은 SSD 의 `SIMULATION` 폴더다.

| 단계 | 상태 |
|---|---|
| 1 진단 (`tools/diag_readonly.sh`) | 완료 (Jetson 결과 대기) |
| 2 디렉토리·토픽 설계 | 완료 |
| 3 드라이버 런치 + 단독 시험 | **구현 완료, WSL 에서 검증. Jetson 에서 `arm:=false` 로 확인 (2026-11-30: `/scan` 29.5 Hz, `/sensors/core` 50 Hz, 카메라 30 Hz). 조이스틱·모터 명령은 아직** |
| 4 주행부 | **구현 완료 (2026-11-30), WSL 에서 검증. Jetson(Orin Nano Super)에 옮겨 모터 없이 확인: 틱 24 ms, 늦은 틱 0 (docs/JETSON_PORTING.md 11번). 데드맨·모터·주행은 아직.** 노드 `drive_core`: 학습한 모델(`models/`)이 카메라 + LiDAR + 속도로 초당 10번 판단한다. 설명과 실측값은 [src/clean_drive/clean_drive/drive_core/README.md](src/clean_drive/clean_drive/drive_core/README.md). Unity 폐루프 확인(`tools/drive_sim_test.sh`)은 아직 안 함 |
| 학습데이터 (시뮬레이션) | 주행자 `clean_sim/teacher` 가 Unity 코스를 돌며 만든다: [tools/teach/README.md](tools/teach/README.md). 지금의 묶음 `Data--FullLap_Empty` (2026-11-28): 30 바퀴, 19,506 샘플 (33 분), 카메라 + LiDAR (실차 30 Hz 배치, 2160 개) + 정답 + 위에서 본 정답 영상(BEV). 직선 속도 0.8–1.1 m/s, 콘 받침과 3.4–7.2 cm. 같은 방식에 상자(LiDAR 교란)와 조명(시야 교란)을 더한 `Data--FullLap_Boxes`: 30 바퀴, 19,798 샘플 (33 분). 빨간불 구간만 짧게 되풀이한 `Data--TrafficSignal` (`teach_many.py --stops`): 60 번, 9,624 샘플 (16 분), 빨간불 정지 47 번 + 초록불 통과 13 번. 연습 직선의 콘 지그재그 (2 번 연속) 만 되풀이한 `Data--ConeZigzag` (`teach_many.py --cones`): 60 번, 8,109 샘플 (14 분), 콘 받침과 3.2–11.1 cm. 연습 직선의 콘 통로 (차선 밖으로 나갔다 돌아오는 커브길) 만 되풀이한 `Data--ConeCurve` (`teach_many.py --corridor`): 87 번, 9,650 샘플 (16 분), 콘 받침과 7.0–10.2 cm. 다섯 묶음을 합쳐 66,687 샘플 (111 분) |

## 개발 구조 규칙 (최우선)

사람이 읽고 이해해서 개발하는 구조가 최우선이다. 자세한 규칙은 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §1.1.

- 노드 하나 = 폴더 하나. `node.py` 는 ROS 배선만, 로직은 같은 폴더의 다른 파일, 설명은 그 폴더의 `README.md`.
- 같은 코드의 사본을 만들지 않는다. 공용 코드는 한 곳에 두고 import 한다.
- 실행 중에 함수를 바꿔 끼우지 않는다. 동작 선택은 YAML 파라미터로만 한다.

두 번째 철학은 **빠르고 가벼운 연산**이다 (§1.2). 센서 토픽 하나에 구독자 하나, 고정 주기에 고정된 일의 양,
핫 패스에 JSON 없음, 노드마다 CPU 예산을 적고 `probe` 로 잰다. 가벼움은 기교가 아니라 단순한 알고리즘으로 얻는다.

## 안전 규칙

- 기본은 `arm:=false`: `vesc_bridge` 가 `/commands/*` 퍼블리셔를 **만들지 않는다**
  (`ros2 topic info -v /commands/motor/duty_cycle` → `Publisher count: 0`).
- `arm:=true` 여도 모터가 도는 조건: 데드맨(버튼 8+9) 을 누르고 있고, `/ackermann_cmd` 가 0.2 s 안에 계속 오고, E-Stop 래치가 없을 때.
  시작 직후에는 데드맨을 한 번 뗐다 눌러야 한다 (재시작해도 저절로 달리지 않음).
- E-Stop: `./run_clean.sh <p> estop` 터미널에서 SPACE. 해제는 `r` 후 데드맨을 뗐다 다시 누름.
- 실차 첫 `arm:=true` 는 **바퀴를 띄우고** `max_speed_mps:=0.5`. 전에 VESC Tool 의 App 명령 timeout(기본 1000 ms)을 확인한다
  (vesc_bridge 가 비정상 종료하면 그것이 마지막 정지 장치).
- 이 폴더 밖은 읽기만 한다. third_party 는 원본 복사본이며 고치지 않는다 (`tools/import_third_party.sh --check`).

## 처음 한 번

```bash
cd ~/clean_ws
tools/import_third_party.sh          # vesc_msgs, vesc_driver, sllidar_ros2 를 src/third_party 로 복사 + SHA256
tools/install_pydeps.sh              # ONNX Runtime 을 clean_ws/pydeps 에 (drive_core 가 모델을 돌리는 데 쓴다. 이 폴더 밖은 건드리지 않음)
./build_clean.sh sim                 # WSL   (vesc_driver, sllidar_ros2 제외)
./build_clean.sh car                 # Jetson (전부)
./run_clean.sh sim test              # 단위시험 94 개 (ROS 그래프 불필요)
./run_clean.sh sim selftest          # vesc_bridge 종단 시험 (전용 도메인 77, 하드웨어 없음)
./run_clean.sh sim check             # 격리·프로세스·장치 점검 (exit 0 이어야 함)
./run_clean.sh sim bench             # 이 기계가 모델을 감당하는지: 한 스텝 시간, CPU, 기록 답과 대조 (ROS 불필요)
```

## Jetson 으로 옮기기

```bash
# WSL 에서. 실차가 쓰는 것만 보낸다: 시뮬레이션 전용(clean_sim, sim 도구)과 PC 전용 도구, 기계마다 다시 만드는
# 폴더는 보내지 않는다. 먼저 -n (모의 실행) 을 붙여 목록을 본다. 자세한 순서: docs/JETSON_PORTING.md
rsync -a --exclude build --exclude install --exclude log --exclude .colcon --exclude 'pydeps*' --exclude node_modules \
      --exclude src/clean_sim --exclude 'tools/sim_*' --exclude tools/teach --exclude tools/model_export \
      --exclude tools/structure_map --exclude tools/dataset --exclude tools/unity_ack_proxy.py --exclude tools/drive_sim_test.sh \
      --exclude 'sim_*.bat' --exclude src.zip --exclude 'structure_now.tldr*' --exclude __pycache__ --exclude .pytest_cache \
      ~/clean_ws/ <user>@<jetson>:~/clean_ws/
# Jetson 에서
bash ~/clean_ws/tools/diag_readonly.sh | tee ~/clean_ws/diag_$(hostname)_$(date +%Y%m%d_%H%M%S).txt   # 결과 공유
cd ~/clean_ws && tools/import_third_party.sh --force   # Jetson 원본으로 다시 복사 (sllidar: ~/sllidar_frequency_20261109 우선)
tools/install_pydeps.sh                                # ONNX Runtime (CPU), wheels/ 의 파일로 인터넷 없이. depthai 가 없으면 --with-depthai
./build_clean.sh car && ./run_clean.sh car test && ./run_clean.sh car selftest && ./run_clean.sh car check
./run_clean.sh car bench                               # 이 보드가 모델을 감당하는지 (약 1분, 차·카메라 불필요)
```

## 실차 3단계 시험 (모터 명령 없음)

```bash
./run_clean.sh car drivers                     # sllidar_node + vesc_driver_node + joy_node + vesc_bridge (arm:=false)
./run_clean.sh car shell                       # 다른 터미널, 같은 격리 환경
  ros2 node list                               # /joy_node /sllidar_node /vesc_bridge /vesc_driver_node
  ros2 topic hz /scan                          # 30 ± 1 Hz
  ros2 topic hz /sensors/core
  ros2 topic hz /joy                           # ≈ 46 Hz
  ros2 topic info -v /commands/motor/duty_cycle   # Publisher count: 0
  ros2 topic echo --once /clean/vesc/state
./run_clean.sh car probe                       # 토픽 주기 + 프로세스별 CPU 표 (10 s)
htop -p $(pgrep -d, -f 'sllidar_node|vesc_driver_node|joy_node|vesc_bridge')
tegrastats --interval 1000

./run_clean.sh car camera snapshot:=true       # 카메라 단독: 640x360 @30 온디바이스 MJPEG
./run_clean.sh car exec ros2 topic hz /clean/debug/camera/compressed   # 30 ± 1 Hz
htop -p $(pgrep -d, -f camera_node)
./run_clean.sh car exec python3 tools/bag_frame.py ~/<팀 bag 디렉토리>   # 방향 비교용 PNG (log/)
```

드라이버 하나씩: `./run_clean.sh car drivers start_lidar:=false start_joy:=false` 등.

## 모델로 주행 (4단계)

```bash
./run_clean.sh car all                                   # 드라이버 4개 + drive_core, arm:=false (모터 명령 없음). 모델: car.yaml 의 drive_core: model
./run_clean.sh car watch                                 # 다른 터미널: 주행 중 볼 것을 1초에 한 줄 (자기 CPU 비용도 표시)
./run_clean.sh car all arm:=true max_speed_mps:=0.5      # 바퀴를 띄우고 먼저. 데드맨(8+9)을 누른 동안만 달린다
./run_clean.sh car all arm:=true model:=resnet18__flip_color   # 다른 모델 (models/ 아래 폴더 이름)
./run_clean.sh car all model:=rlpd_bright_61552_c4 providers:=TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider   # RLPD 모델 (yaw rate 사용): 올리는 순서는 docs/JETSON_PORTING.md 17번
./run_clean.sh car all record:=true                      # 모델이 본 영상·스캔과 낸 답을 log/drive_record_car_<시각>/ 에 남김
tools/drive_session.sh start arm:=true max_speed_mps:=0.5   # 위 전부 + 토픽 기록 + 매초 감시를 한 폴더(log/session_<시각>/)에. ssh 로도 됨
tools/drive_session.sh stop                              # 내리고 나서: ./run_clean.sh car exec python3 tools/drive_session_report.py
```

- `drive_core` 는 데드맨을 누르는 순간 빈 기억으로 주행을 시작하고, 떼면 `HOLD` 로 선다. 빨간불은 `RED_STOP`.
- 시뮬레이션: Unity 를 켜고 `tools/drive_sim_test.sh` (한 번 주행 + 채점), Unity 없이 노드만: `tools/drive_replay.sh ~/teach_runs/Data--FullLap_Empty/d000`.
- 새 모델 넣기: `tools/model_export/README.md`.

## 시뮬레이션 (WSL + Unity AutoDRIVE)

```bash
tools/install_pydeps.sh --receiver   # 처음 한 번: 수신부의 Socket.IO 패키지를 pydeps_receiver/ 에
tools/sim_start.sh                   # 수신부 + sim_joystick, sim_lidar, sim_oak, unity_vesc, vesc_bridge (arm:=true)
#                                      Unity: Play, Connect, Game 창에서 Q+E = 데드맨
./run_clean.sh sim camera            # 다른 터미널 (선택): JPEG 축소 디코드 시험
./run_clean.sh sim probe             # 측정
tools/sim_start.sh stop              # 끝내기
```

시뮬레이션에 필요한 것은 전부 이 워크스페이스 안에 있다 (`src/clean_sim`, 2026-12-02 부터).
Unity 와 ROS 사이의 수신부(`clean_sim/receiver`)와 센서 노드 셋(`sim_lidar`, `sim_oak`, `sim_joystick`)은
기존 `~/project/F1tenth` 의 것을 이 워크스페이스의 구조 규칙에 맞게 옮긴 것이다 (docs/ARCHITECTURE.md §12).
따로 띄울 때: `tools/sim_up.sh receiver`, 그리고 `./run_clean.sh sim drivers unity_car_model:=true arm:=true`.

### Unity 실차 모델 (2026-11-25 실측값)

차가 duty 에 반응하는 방식(속도 곡선, 시정수, duty 0 에서의 감속)은 Unity 안에 있다.
`VehicleController.cs` 에 `Real Car Model` 항목이 추가되어 있다 (원본은 `AutoDRIVE/_clean_ws_backup/`).
Unity 의 F1TENTH Vehicle Controller 에서 `Real Car Model` 을 켜고 `Steering Limit` 을 26.2 로 둔다.
`unity_vesc` 는 값을 넘겨주기만 한다. `Real Car Model` 을 끈 예전 방식(`sim_vesc` 가 차의 반응을 계산)은
이 워크스페이스에서 없앴다.

Unity 없이 배관만 볼 때는 팀 bag 사본을 같은 도메인에 재생한다 (센서 토픽만, `/commands/*` 는 재생하지 않음):
`./run_clean.sh sim exec ros2 bag play <bag 사본> --loop --topics /scan /sensors/core /oak/rgb/image_raw/compressed`

알려진 sim 한계: sim_vesc 는 마찰이 없어 팀 피드포워드로는 저속이 목표보다 빠르다 (0.15 → 0.21 m/s, 0.3 → 0.34 m/s).
0.6 m/s 이상은 맞는다. 자세한 수치는 ARCHITECTURE.md §10.

## 구성

| 경로 | 내용 |
|---|---|
| `run_clean.sh` | 격리 실행기: `<car\|sim> <check\|drivers\|camera\|drive\|all\|estop\|bench\|watch\|probe\|selftest\|test\|shell\|exec>` |
| `build_clean.sh` | 격리 빌드 |
| `src/clean_msgs` | `VescBridgeState`, `DriveState`, `SimTruth` (시뮬레이션 전용) |
| `src/clean_drivers` | 노드별 폴더: `vesc_bridge/` (안전 게이트 + 1112 속도/조향 매핑), `estop_keyboard/`, `camera/` (프레임 소스 + 단독 시험 노드) |
| `src/clean_drive` | 노드별 폴더: `drive_core/` (학습한 모델로 주행: 입력 변환, 모델 실행, 모드 판단) |
| `models/` | 모델 폴더 (`spec.yaml`, `policy.onnx`, `guard.onnx`, `check.npz`). 지금: `p_core_no_distill` (기본), `resnet18__flip_color`, `rlpd_bright_61552_c4` (RLPD 액터) |
| `pydeps/` | ONNX Runtime (`tools/install_pydeps.sh` 가 만든다. 기계마다 따로, 저장·전송하지 않음) |
| `wheels/` | Jetson(aarch64, Python 3.10)용 설치 파일: `onnxruntime` 1.23.2, `depthai` 2.34.0.0. 보드에 인터넷이 없어도 `install_pydeps.sh` 가 이것을 쓴다 |
| `src/clean_sim` | 시뮬레이션 전용 노드 (실차에는 없다): `unity_vesc/` (Unity 차 연결), `sim_truth/` (Unity 정답 정보 → `/sim/truth`), `sim_bev/` (Unity 가 위에서 본 정답 영상 → `/sim/bev/compressed`), `teacher/` (학습데이터용 주행자) |
| `src/clean_bringup` | `drivers.launch.py`, `camera_test.launch.py`, `drive.launch.py`, `all.launch.py`, `teach.launch.py` (sim 전용), 프로파일 `car.yaml` / `sim.yaml`, 실차 드라이버 설정 |
| `src/third_party` | 원본 복사본 + `MANIFEST.sha256` |
| `tools/` | 진단, 복사, sim 실행, 측정(`perf_probe.py`), 보드 벤치(`drive_bench.py`), 주행 중 감시(`drive_watch.py`), 재생·폐루프 시험(`drive_replay.sh`, `drive_sim_test.sh`), 모델 변환(`model_export/`), 브리지 종단 시험, bag 프레임 추출, `teach/` (학습데이터 만들기), `sim_calib/`, `dataset/` |
| `log/` | 노드 로그(`log/ros`), selftest 로그, 카메라 스냅샷 |

환경 변수: `CLEAN_DOMAIN_ID` (42), `CLEAN_LOCALHOST_ONLY` (1, 노트북에서 보려면 0), `CLEAN_FORCE=1` (다른 ROS 프로세스가 있어도 실행, 비권장).
