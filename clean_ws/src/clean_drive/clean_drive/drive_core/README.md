# drive_core

학습한 모델이 차를 모는 노드. 카메라 영상 + LiDAR 스캔 + 측정 속도(RLPD 액터는 yaw rate 도)를 초당 10번 모델에 넣고, 조향각과 속도를 `/ackermann_cmd` 로 보낸다.
duty·서보로 바꾸는 일과 안전 게이트(데드맨, E-Stop, 명령 끊김)는 `vesc_bridge` 가 한다.

| 파일 | 역할 |
|---|---|
| `node.py` | ROS 배선만: 카메라 열기, 틱 타이머(10 Hz), 입력 꺼내기, 명령·상태 발행 |
| `decide.py` | 한 틱의 판단: 어떤 모드인지, 어떤 명령을 낼지 (ROS 없음) |
| `model.py` | 모델 폴더(`models/<이름>/`) 읽기, 한 스텝 실행, 신호등 가드 (ROS 없음, ONNX Runtime) |
| `inputs.py` | 센서값 → 모델이 학습한 형태의 배열: 영상, LiDAR 360칸, 속도. 스캔에서 차체가 찍히는 방향 지우기 (ROS 없음) |
| `record.py` | 모델이 본 영상·스캔과 낸 답을 학습 샘플 모양으로 남기기 (`record:=true` 일 때만, ROS 없음) |
| `timing.py` | 틱 시간과 명령 간격 집계 (ROS 없음) |

- 입력: 카메라(실차: OAK 를 이 프로세스에서 직접 엶 / sim: `/oak/rgb/image_raw/compressed`), `/scan`, `/sensors/core`, `/clean/vesc/state`. yaw rate 를 받는 모델일 때만: 실차는 같은 OAK 의 자이로, sim 은 `/oak/imu/data`
- 출력: `/ackermann_cmd` (매 틱), `/clean/drive/state` (2 Hz, `clean_msgs/DriveState`)
- 파라미터: `clean_bringup/config/car.yaml`, `sim.yaml` 의 `drive_core:` 절
- 실행: `./run_clean.sh <car|sim> drive [model:=<이름>] [record:=true]` (드라이버가 떠 있어야 함) 또는 `./run_clean.sh <car|sim> all`
- 시험: `test/drive_core/`, `./run_clean.sh <car|sim> test`, `tools/drive_replay.sh` (기록 주행 재생으로 노드 전체), `tools/drive_sim_test.sh` (Unity 폐루프), `tools/drive_bench.py` (이 기계에서 모델이 도는지)
- `ros2 node list` 에는 `/drive_core` 와 `/drive_core_inputs` 두 개가 보인다 (아래 "입력을 받는 방식").

## 모드

| 모드 | 조건 | 내보내는 명령 |
|---|---|---|
| `WAIT_INPUTS` | 영상·스캔·속도·vesc_bridge 상태 중 아직 한 번도 안 온 것이 있음 | 속도 0, 조향 0 |
| `HOLD` | vesc_bridge 가 `DEADMAN` 또는 `ESTOP` (사람이 차를 잡고 있음) | 속도 0, 조향 0 |
| `STALE` | 영상·스캔·속도(yaw rate 를 받는 모델은 그것도)가 `stale_sec`(0.5 s)보다 오래됨 | 속도 0, 조향은 직전 값 |
| `DRIVE` | 그 밖 | 모델의 조향과 속도 |
| `RED_STOP` | 신호등 가드가 빨간불이라고 함 (확률 0.7 초과가 3장 연속) | 모델의 조향, 속도 0 (RLPD 액터: 조향 0, 속도 0, 정책은 돌지 않음) |
| `FAULT` | 카메라 오류, 또는 모델이 숫자가 아닌 값을 냄 | 속도 0, 조향 0 |

- 어느 모드에서나 매 틱 명령을 보낸다. 그래서 vesc_bridge 의 `CMD_TIMEOUT` 은 "이 노드가 늦거나 죽었다" 한 가지만 뜻한다.
- `WAIT_INPUTS`·`HOLD`·`FAULT` 뒤에는 모델의 기억(GRU 128개 값)과 빨간불 연속 횟수를 비우고 시작한다. 학습과 시험 주행이 모두 "정지 상태에서 빈 기억으로 출발"이었기 때문이다. 실차에서는 **데드맨을 누르는 순간이 주행 시작**이 된다.
- 속도 상한은 여기 두지 않았다. `vesc_bridge` 의 `max_speed_mps` 하나가 자른다 (`./run_clean.sh car all max_speed_mps:=0.5`).
- 시작할 때 다른 노드가 `/ackermann_cmd` 를 보내고 있으면 명령을 한 번도 내지 않고 끝난다.

## 모델 폴더

`models/<이름>/` = `spec.yaml`(학습 때의 영상 크기·정규화, LiDAR 묶는 법, 스케일, 가드 수치) + `policy.onnx` + `guard.onnx` + `check.npz`(기록 입력과 PC 가 낸 답).
`tools/model_export/export_model.py` 가 학습 결과에서 만들고, 만들 때 원본 학습 코드(PyTorch)와 스텝 단위로 대조한다.
코드에는 모델별 숫자가 없다. 모델을 바꾸려면 폴더를 추가하고 `model:=<이름>` 으로 고른다.

지금 있는 두 개 (2026-11-30, 기록 주행 4개 1,216 스텝에서 원본과 대조):

| 모델 | 파라미터 | 원본과의 차이 (최대) | 빨간불 판정 불일치 |
|---|---|---|---|
| `p_core_no_distill` (작은 CNN) | 440,402 | 조향 0.00001°, 속도 0.0000001 m/s | 0 / 1,216 |
| `resnet18__flip_color` (사전학습 백본) | 11,574,514 | 조향 0.00005°, 속도 0.000002 m/s | 0 / 1,216 |

## RLPD 액터 (`interface: action`, 2026-12-03)

`spec.yaml` 에 `interface: action` 이 있으면 `model.py` 가 아래처럼 먹인다. 학습 쪽 코드(`Model--RLPD/rlpd_core/unity_env.py`, `inference.py`)와 같은 규칙이고, 숫자는 모두 `spec.yaml` 에 있다.

| 입력 | 내용 |
|---|---|
| `fpv` | uint8 [1,3,180,320] (정규화는 모델 안에서) |
| `lidar` | [1,360]. 원시각 ±45.5° 안(차 뒤쪽), 0.05 m 미만, 40 m 초과는 반사 없음 → 15 m 로 자르고 6개마다 가장 가까운 값 ÷ 15 |
| `current_speed` | 측정 속도 m/s 그대로 |
| `yaw_rate` | rad/s, 왼쪽 회전이 양수. 실차: `−(자이로 y − gyro_bias_radps)` (`car.yaml` 의 `gyro_yaw_axis`, `gyro_yaw_sign`), 100 Hz 로 재서 최근 5개의 평균 |
| `prev_action` | 정책의 직전 행동을 ±0.999 로 자른 것. 출발 때 0 |
| `h_prev` | 기억 [1,1,256]. 출발 때 0 |

- 출력 `action` 2개 → 조향 = a0 × 25°, 속도 = (a1 + 1) / 2 × 1.1 m/s.
- 빨간불(`guard.policy_waits: true`): 가드가 세우는 동안 정책을 부르지 않고, 초록이 되면 기억과 `prev_action` 을 비우고 다시 시작한다.
- yaw rate 가 한 번도 안 오면 `WAIT_INPUTS`, 0.5 s 넘게 끊기면 `STALE`.
- 만들기: `tools/model_export/export_rlpd.py` (README 는 그 폴더). 보드에 올리는 순서: `docs/JETSON_PORTING.md` 17번.

| 모델 | 원본과의 차이 (최대, 1,488 스텝) | 한 스텝 (PC, CPU 1 스레드) | 노드 전체 재생 |
|---|---|---|---|
| `rlpd_bright_61552_c4` (`Model--RLPD/runs/fulllap_bright_61552/cycle_004` 의 액터) | 조향 0.00005°, 속도 0.000002 m/s | 중앙값 20.5 ms, 95 %: 23.0 ms | 틱 22 ~ 26 ms, 늦은 틱 0 (6 회 중 5 회) |

## 설계에서 잰 것 (2026-11-30, PC: i7-14700HX, WSL2. CPU % 는 코어 하나 기준)

**입력을 받는 방식.** 노드는 스캔(30 Hz)과 속도(50 Hz)를 초당 10번만 쓴다. 메시지마다 콜백을 받으면 필요 없는 깨어남이 초당 80번 생긴다.
그래서 세 토픽(`/scan`, `/sensors/core`, `/clean/vesc/state`)은 콜백 없이, 틱에서 가장 새 메시지 하나를 꺼낸다 (`node.py` 의 `newest()`:
큐 길이 1인 구독을 돌리지 않는 두 번째 노드 `drive_core_inputs` 에 두고, rclpy 실행기가 쓰는 것과 같은 `take_message` 를 틱에서 부른다).

| 받는 방식 (스캔 30 Hz + 속도 50 Hz, 10 Hz 로 사용) | CPU |
|---|---|
| 메시지마다 콜백 | 4.6 % |
| 메시지마다 콜백, 풀기는 틱에서 (raw) | 3.2 % |
| 틱에서 꺼내기 (지금 방식) | 1.0 % |

**영상.** 실차 카메라는 640×360 을 준다 (`camera_node` 와 같은 설정). 모델 입력 320×180 은 2×2 평균으로 만든다 (0.07 ms).
학습 샘플은 320×180 으로 줄인 뒤 JPEG(품질 90)로 저장한 것이라, 모델은 JPEG 를 거친 영상만 보았다. 이 단계를 빼도 되는지 기록 주행으로 쟀다:

| 영상 만드는 법 (한 바퀴 698 판단) | 작은 CNN: 정답과의 조향 차이 / 학습 방식과의 차이(평균, 최대) | resnet18: 같은 값 |
|---|---|---|
| 학습 샘플과 같은 방식 (전체 해상도 → 320×180 → JPEG 90) | 0.980° / — | 1.586° / — |
| 640×360 → 320×180, JPEG 없음 | 0.992° / 0.12°, 1.07° | 1.693° / 0.60°, 3.82° |
| 640×360 → 320×180 → JPEG 90 (**지금 방식**) | 0.979° / 0.04°, 0.24° | 1.600° / 0.16°, 1.02° |

JPEG 왕복은 0.4 ms(연속 실행) ~ 2 ms(10 Hz 로 띄엄띄엄 실행) 이고 resnet18 에서는 뺐을 때 오차가 7 % 늘어 남겨 두었다. `jpeg_as_trained: false` 로 끌 수 있다.
신호등 가드의 160×64 축소는 두 학습이 모두 PIL 의 bilinear 로 했으므로 같은 함수로 한다.

**한 스텝에 걸리는 시간** (`./run_clean.sh sim bench`, 10 Hz 로 띄엄띄엄, 640×360 프레임부터):

| 모델, 스레드 | 중앙값 | 95 % | 영상 / 정책 / 가드 | 프로세스 CPU | 연속 실행 시 |
|---|---|---|---|---|---|
| `p_core_no_distill`, 1 | 4.7 ms | 6.1 ms | 2.1 / 1.9 / 0.7 ms | 4.6 % | 1.8 ms |
| `resnet18__flip_color`, 1 | 37.2 ms | 41.5 ms | 2 / 34.7 / 0.7 ms | 37 % | 33 ms |
| `resnet18__flip_color`, 4 | 19 ~ 35 ms | 22 ~ 41 ms | 정책 18 ~ 31 ms | 57 ~ 102 % | 15 ~ 23 ms |

resnet18 의 4 스레드 값은 두 번 재서 크게 달랐다 (이 PC 는 빠른 코어와 느린 코어가 섞여 있다). CPU 여러 개로 버티는 설정은 믿기 어렵고, 이 모델은 GPU 가 맞다.

**노드 전체** (기록 주행을 토픽으로 재생, `tools/drive_replay.sh`, `p_core_no_distill`):

| 항목 | 값 |
|---|---|
| 틱 (입력 꺼내기 + 모델 + 명령) | 중앙값 5.1 ms, 최대 8.3 ms (예산: 주기의 30 % = 30 ms) |
| 명령 간격 | 최대 110 ms, 늦은 틱 0 / 705, vesc_bridge `CMD_TIMEOUT` 0 / 676 |
| 선생님 판단과의 차이 (명령 543개) | 조향 평균 0.99° (95 %: 3.31°), 속도 0.026 m/s |
| 빨간불 구간 (선생님이 서 있던 명령 22개) | 22개 모두 속도 0 |
| 입력이 끊긴 뒤 | 0.5 s 뒤 `STALE`, 속도 0 |
| CPU: sim 프로파일 (JPEG 디코드 포함) / 실차 파라미터 + 가짜 OAK | 7.2 % / 4.8 %, 메모리 191 MB |

## 실차 입력에 맞춘 것

- **스캔의 차체**: 실차 LiDAR 는 원시각 −58.7…−46.1°, 45.3…56.7° 에서 차 자신(6 cm)을 본다. 학습한 시뮬레이션 스캔에는 없으므로 `car.yaml` 의 `scan_ignore_deg: [-61, -46, 45, 59]` 로 그 방향을 "반사 없음"으로 바꿔 모델에 준다 (`inputs.ScanSectors`). 실차 기록에서 이 처리가 없으면 조향이 평균 0.9° 달라졌다. 장착이 바뀌었는지는 `tools/scan_body_check.py` 로 차에서 확인한다. `sim.yaml` 에는 없다.
- **기록**: 실차에서는 카메라가 ROS 토픽이 아니라 bag 에 영상이 남지 않는다. `record:=true` 면 모델 스텝마다 영상(모델이 본 320×180 JPEG 그대로), 스캔, 속도, 모델의 답을 `log/drive_record_<프로파일>_<시각>/` 에 학습 샘플과 같은 모양으로 남긴다. 재생 시험에서 켠 채로 틱 4.9 ms (끈 것과 같음), 207 스텝에 2.4 MB.
- 실차 기록(2026-11-25)에 모델을 돌려 본 결과는 `docs/JETSON_PORTING.md` 9번.

## CPU 예산

| 프로세스 | PC 실측 | 비고 |
|---|---|---|
| `drive_core` (`p_core_no_distill`) | 4.8 % (실차 파라미터) | 틱 10 Hz, 콜백 없음. Jetson 값은 `./run_clean.sh car bench` 와 `watch` 로 잰다 |
| `vesc_bridge` | 5.1 % | `/sensors/core` 50 Hz + `/joy` 약 46 Hz 를 콜백으로 받는다. Jetson 에서 무거우면 같은 "틱에서 꺼내기"로 바꿀 수 있다 (안전 노드라 아직 그대로 둠) |

## 아직 확인하지 못한 것

- Jetson 에서의 실제 시간과 CPU (PC 수치만 있음). 보드에 맞는지는 `./run_clean.sh car bench` 가 1분 안에 말해 준다.
- 실제 OAK 로 여는 경로 (`DepthAISource`). PC 에서는 depthai 를 흉내 낸 모듈로 이 노드의 호출 순서와 30 fps 수신만 확인했다.
- GPU 실행 (`CUDAExecutionProvider`, `TensorrtExecutionProvider`). 코드는 있으나 NVIDIA 의 Jetson 용 ONNX Runtime 이 있어야 하고, 한 번도 돌려 보지 못했다.
- 실차 영상에서의 주행. 모델은 Unity 영상으로만 학습했다.
- RLPD 액터: 실제 OAK 에서 자이로를 여는 경로(PC 에서는 depthai 를 흉내 낸 모듈로 호출만 확인)와 축·부호(`tools/gyro_check.py`), 보드 GPU 에서의 시간과 답.
