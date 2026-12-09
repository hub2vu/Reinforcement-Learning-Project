# Jetson 이식 순서와 주행 중 점검

작성 2026-11-30. 주행 노드(`drive_core`)까지 PC(WSL)에서 만들고 확인한 상태에서, 보드에 옮겨 차를 굴리기까지의 순서다.
**아래 수치는 모두 PC(i7-14700HX, WSL2) 실측이고, Jetson 에 대한 값은 "추정"이라고 적은 것뿐이다.** 보드에서 재는 명령을 단계마다 적었다.

## 1. PC 에서 끝낸 것 / 보드에서만 할 수 있는 것

| 끝낸 것 (PC) | 확인 방법 |
|---|---|
| 주행 노드 `drive_core` (모델 실행, 모드 판단, 상태 발행) | 단위시험 88개 통과, 기록 주행 재생으로 노드 전체 동작 확인 |
| 모델 2개를 ONNX 로 변환, 원본 학습 코드와 대조 | 1,216 스텝에서 조향 차이 최대 0.00005°, 빨간불 판정 불일치 0 |
| 보드용 벤치(`bench`), 주행 중 감시(`watch`), 재생 시험(`drive_replay.sh`) | PC 에서 실행 확인 |
| 추론 라이브러리를 clean_ws 안에만 설치하는 스크립트 | `tools/install_pydeps.sh` |

| 보드에서만 할 수 있는 것 | 왜 |
|---|---|
| 실제 시간·CPU·온도 | PC 수치로는 추정만 가능 |
| OAK 를 직접 여는 경로 | PC 에는 카메라가 없다 (depthai 를 흉내 낸 모듈로 호출 순서만 확인) |
| 드라이버 4개(`sllidar_node`, `vesc_driver_node`, `joy_node`, `vesc_bridge`)의 실기 동작 | 3단계부터 "Jetson 실측 대기" 상태 |
| GPU 실행 (resnet18 을 쓸 때만) | NVIDIA 의 Jetson 용 ONNX Runtime 이 필요, PC 에서 돌려 보지 못함 |
| Unity 폐루프로 새 노드 확인 | 이번 작업 때 Unity 가 꺼져 있었다. 켠 뒤 `tools/drive_sim_test.sh` 한 줄 (PC 에서) |

## 2. 옮기기와 첫 확인 (차를 움직이지 않는다)

```bash
# PC(WSL) 에서. 실차가 쓰는 것만 보낸다 (2026-12-02 부터): 시뮬레이션 전용 clean_sim 과 sim 도구, PC 전용 도구,
# 기계마다 다시 만드는 폴더는 보내지 않는다. models/ (52 MB) 와 wheels/ (28 MB) 는 같이 간다. 먼저 -n 을 붙여 목록을 본다.
# (2026-11-30 의 첫 복사는 워크스페이스 전체를 보냈다: 보드에 clean_sim, tools/teach, tools/model_export 가 남아 있다)
rsync -a --exclude build --exclude install --exclude log --exclude .colcon --exclude 'pydeps*' --exclude node_modules \
      --exclude src/clean_sim --exclude 'tools/sim_*' --exclude tools/teach --exclude tools/model_export \
      --exclude tools/structure_map --exclude tools/dataset --exclude tools/unity_ack_proxy.py --exclude tools/drive_sim_test.sh \
      --exclude 'sim_*.bat' --exclude src.zip --exclude 'structure_now.tldr*' --exclude __pycache__ --exclude .pytest_cache \
      ~/clean_ws/ <user>@<jetson>:~/clean_ws/

# Jetson 에서
cd ~/clean_ws
bash tools/diag_readonly.sh | tee diag_$(hostname)_$(date +%Y%m%d_%H%M%S).txt   # 보드, JetPack, Python, depthai 버전 (읽기만 함)
tools/import_third_party.sh --force          # vesc / sllidar 원본을 Jetson 것으로 다시 복사
tools/install_pydeps.sh --plan               # 무엇을 어디서 설치할지만 표시. wheels/ 에 이 보드용 파일이 있으면 인터넷 없이 된다
tools/install_pydeps.sh                      # ONNX Runtime (CPU) 을 clean_ws/pydeps 에
python3 -c "import depthai" || tools/install_pydeps.sh --with-depthai   # OAK 용 파이썬 모듈이 없을 때만 (레거시는 ROS 드라이버라 없을 수 있다)
./build_clean.sh car
./run_clean.sh car test                      # 94 passed 여야 함 (모델 2개의 기록 답 대조 포함)
./run_clean.sh car selftest                  # 25/25
./run_clean.sh car check                     # 아래 3번
./run_clean.sh car bench                     # 이 보드가 모델을 감당하는가 (약 1분). 아래 5번
```

`bench` 는 ROS·카메라·차 없이 돈다. 마지막 줄이 `-> OK` 이고 `1 answers` 가 `SAME` 이면 다음으로 간다.

## 3. 레거시 노드 끄기

clean_ws 는 레거시를 끄지도, 고치지도 않는다. `./run_clean.sh car check` 가 떠 있는 ROS 프로세스를 표로 보여주고,
막는 것이 있으면 `BLOCK` 으로 표시한 뒤 시작을 거부한다 (`/dev/ttyACM0` 을 누가 잡고 있는지, OAK 를 쓰는 프로세스가 있는지도 본다).

- 터미널에서 띄운 것: 그 터미널에서 Ctrl+C.
- 부팅 때 자동으로 뜨는 것(systemd): `diag_readonly.sh` 결과에 서비스 이름이 나온다. `sudo systemctl stop <이름>` 으로 **멈추기만** 한다
  (`disable` 하지 않으면 다음 부팅에 그대로 돌아온다. 설정 파일은 건드리지 않는다).
- 다시 `./run_clean.sh car check` → `checks passed`.

clean 쪽은 도메인 42 + localhost 전용이라, 다른 도메인의 레거시 노드와 토픽이 섞이지는 않는다. 막는 이유는 장치(VESC 직렬 포트, OAK, LiDAR)를 동시에 못 쓰기 때문이다.

## 4. 단계별로 올리기

| 단계 | 명령 | 통과 기준 |
|---|---|---|
| A 드라이버, 모터 명령 없음 | `./run_clean.sh car drivers` | README "실차 3단계 시험": `/scan` 30 Hz, `/sensors/core` 50 Hz, `/joy`, `/commands/*` 발행자 0. 그리고 `./run_clean.sh car exec python3 tools/scan_body_check.py` 가 `-> OK` (LiDAR 에 차체가 찍히는 방향이 `car.yaml` 의 `scan_ignore_deg` 안에 있는지) |
| B 카메라 단독 | `./run_clean.sh car camera snapshot:=true` | 30 fps, 스냅샷의 방향과 보이는 범위가 팀 영상과 같음 (2026-11-30 확인: `ROTATE_180_DEG` 여야 바로 선다, 11번). **확인 뒤 끈다** (OAK 는 한 프로세스만 연다). `orientation` 을 바꿔야 했다면 `car.yaml` 의 `camera_node:` 와 `drive_core:` **두 곳**을 같이 바꾼다 |
| C 주행 노드, 모터 명령 없음 | `./run_clean.sh car all record:=true` + 다른 터미널 `./run_clean.sh car watch` | 아래 6번 표의 값이 한계 안. 데드맨을 누르면 `HOLD → DRIVE`, 떼면 `HOLD` |
| D 바퀴 띄우고 모터 | `./run_clean.sh car all arm:=true max_speed_mps:=0.5` + `./run_clean.sh car estop` | 데드맨을 누른 동안만 바퀴가 돈다. 떼면 즉시 정지. E-Stop(SPACE) 정지. `drive_core` 를 Ctrl+C 하면 0.2 s 안에 정지 |
| E 바닥, 저속 | 같은 명령 (0.5 m/s) | 차선 유지, `watch` 경고 없음 |
| F 바닥, 학습 속도 | `max_speed_mps` 를 빼면 1.1 m/s | 〃 |

- C 단계에서 차를 트랙에 놓고 손으로 밀거나 들고 다니며 `watch` 의 `cmd … deg` 가 차선을 따라 움직이는지 본다. 빨간불 앞에 두면 `red` 값이 오르고 `RED_STOP` 이 떠야 한다 (**실제 신호등을 알아보는지는 아직 근거가 없다**: 9번). `record:=true` 로 남은 `log/drive_record_car_<시각>/` 의 영상이 모델이 실제로 본 것이다.
- D 전에 VESC Tool 의 App 명령 timeout(기본 1000 ms)을 확인한다. `vesc_bridge` 가 비정상 종료했을 때의 마지막 정지 장치다.
- C 에서 `vesc_bridge` 가 `LAUNCH_FAIL` 을 보고하는 것은 정상이다 (`arm:=false` 라 차가 안 움직이는데 속도 명령이 있으므로).

## 5. 보드가 모델을 감당하는가

`./run_clean.sh car bench [--model <이름>] [--threads N] [--providers ...]` 가 말해 준다. 판정 기준은 "한 스텝이 주기(100 ms)의 30 % = 30 ms 이내".

PC 실측과, 코어 하나의 속도 비로 어림한 값 (**추정**: Orin Nano 의 Cortex-A78AE 는 이 PC 코어의 1/3 ~ 1/4, 구형 Jetson Nano 의 Cortex-A57 은 1/8 ~ 1/10 이라고 가정):

| | PC 실측 (CPU 1 스레드) | Orin Nano 추정 | 구형 Nano 추정 |
|---|---|---|---|
| `p_core_no_distill` 한 스텝 (중앙값 / 95 %) | 4.7 / 6.1 ms | 15 ~ 25 ms → 예산 안 | 40 ~ 60 ms → 예산 초과, 주기 안 |
| `drive_core` CPU (실차 파라미터) | 코어의 4.8 % | 15 ~ 20 % | 40 ~ 50 % |
| `vesc_bridge` CPU | 코어의 5.1 % | 15 ~ 20 % | 40 ~ 50 % |
| `resnet18__flip_color` 한 스텝 | 37 / 41 ms | 110 ~ 170 ms → **CPU 로는 불가** | 불가 |
| 메모리 (`drive_core`) | 191 MB (resnet18: 약 260 MB) | 같음 | 같음 |

- 작은 모델(`p_core_no_distill`, 44만 파라미터, 한 스텝 약 5천만 곱셈)은 GPU 없이 CPU 코어 하나로 돈다. **첫 이식은 이 모델 + CPU** 가 가장 빠르다 (GPU 용 라이브러리가 필요 없다).
- resnet18(1,157만 파라미터, 약 21억 곱셈)은 GPU 가 있어야 한다: NVIDIA 의 Jetson 용 `onnxruntime-gpu` 휠을 `tools/install_pydeps.sh --wheel <파일>` 로 설치하고
  `car.yaml` 의 `providers` 를 `[TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider]` 로 바꾼 뒤 `bench --providers ...` 로 잰다.
  TensorRT 는 첫 실행 때 엔진을 만드느라 몇 분 걸리고 `models/<이름>/trt_cache/` 에 남긴다. **이 경로는 PC 에서 돌려 보지 못했다.**
- `bench` 가 예산을 넘는다고 하면: 전원 모드를 먼저 본다 (`bench` 첫 줄에 지금 모드와 CPU 클럭이 나온다. 최대 성능 모드의 번호는 보드마다 달라 `nvpmodel` 설정 파일에서 확인한다. `sudo jetson_clocks` 는 클럭을 최대로 고정한다). 그다음 `--threads 2`.
- 속도와의 관계: 1.1 m/s 에서 차는 100 ms 에 11 cm 간다. 한 스텝이 PC 보다 15 ms 길어지면 그동안 1.7 cm 더 간다. 시뮬레이션은 실차의 조향 지연(90 ms)과 카메라 지연을 넣고 학습·시험했으므로, 추가로 생기는 것은 이 스텝 시간 차이뿐이다. 첫 주행을 0.5 m/s 로 하는 이유이기도 하다.

## 6. 주행 중에 볼 것

`./run_clean.sh car watch` 가 1초에 한 줄로 보여주고, 한계를 넘으면 `!!` 줄을 낸다. 같은 값이 `log/drive_watch_car_<시각>.csv` 에 남는다. Ctrl+C 하면 최악값 요약이 나온다.

| 보는 값 | 한계 | 넘으면 뜻하는 것 | 조치 |
|---|---|---|---|
| `tick` 최대 | 30 ms | 한 틱이 주기의 30 % 초과: 보드가 모델에 빠듯함 | 전원 모드, `threads`, GPU, 더 작은 모델 |
| `period max` | 150 ms | 명령이 반 주기 넘게 늦음 (200 ms 면 vesc_bridge 가 세움) | 위와 같음. 다른 무거운 프로세스가 있는지 `cpu` 칸 확인 |
| `late`, `stale` 이 늘어남 | 0 | late: 명령 지연 / stale: 영상·스캔·속도가 0.5 s 넘게 안 옴 | stale 이면 `!!` 줄의 이유(picture / scan / speed)에 해당하는 드라이버 확인 |
| `camera` fps | 25 미만 | OAK 가 느리게 줌 (USB 2 로 붙었거나 케이블) | `drive_core` 시작 로그의 `usb SUPER` 여부 |
| `camera` / `scan` 나이 | 100 ms | 모델이 오래된 입력을 봄 (학습 때 약 20 ms) | 드라이버 주기, CPU 포화 여부 |
| `bridge` 상태 | `RUNNING` | `CMD_TIMEOUT`: 명령이 늦게 옴 / `FF_ONLY`: `/sensors/core` 끊김 / `LAUNCH_FAIL`(arm 일 때): 출발 실패 | 각 `!!` 줄 참고 |
| 프로세스별 `cpu` | 85 % | 파이썬 노드는 코어 하나만 쓴다. 100 % 에 가까우면 더 빨라질 수 없음 | `vesc_bridge` 가 그러면 README(drive_core) "CPU 예산" 참고 |
| `busiest core` | 95 % | 코어 하나가 꽉 참 | 〃 |
| `free` 메모리 | 400 MB 미만 | 스왑으로 넘어가면 틱이 튄다 | 다른 프로세스 정리 |
| 온도 | 80 °C | 곧 보드가 스스로 클럭을 낮춤 (`clock` 칸이 100 % 아래로) | 팬, 전원 모드 |
| 배터리 | 10.5 V 미만 | 3셀 기준 셀당 3.5 V | 교체 |

주행 전 한 번만 보면 되는 것: `bench` 첫 줄의 전원 모드와 CPU 클럭, `drive_core` 시작 로그의 `one step takes … ms` 와 카메라 줄(`usb`, 해상도, 방향).

## 7. 점검 도구가 보드 자원을 얼마나 쓰는가

`drive_core` 가 재생 주행으로 도는 동안 도구를 하나씩 켜서 그 도구의 CPU 를 쟀다 (PC, 코어 하나 기준 %, 10초). 도구를 켜도 `drive_core`(6.6 ~ 7.6 %)와 `vesc_bridge`(4.2 ~ 6.2 %)의 값은 측정 오차 안에서 그대로였다.

| 도구 | CPU (PC 실측) | 주행 중 사용 |
|---|---|---|
| `./run_clean.sh car watch` (CSV 포함) | 0.4 ~ 0.5 % (보드 실측 1.9 %) | 권장. 콜백 없이 1초에 한 번 꺼내 읽는다. 자기 비용을 매 줄 끝에 `watch x %` 로 표시 |
| `top -b -d 1` | 0.1 % (프로세스 수에 비례) | 가능 |
| `ros2 topic echo /clean/drive/state` | 0.4 % | 가능 (2 Hz 토픽) |
| `ros2 topic hz /ackermann_cmd` | 0.5 % | 가능 |
| `ros2 topic hz /scan` | 1.2 % | 잠깐만 |
| `ros2 topic hz /sensors/core` | 2.1 % | 잠깐만 |
| `ros2 bag record` (명령, 두 상태, `/sensors/core`) | 2.1 %, 14초에 0.2 MB | 주행 기록용으로 가능 |
| `ros2 bag record` + `/scan` | 2.7 %, 14초에 5.7 MB | 필요할 때만 |
| `./run_clean.sh car probe` | 5.7 % | 주행 전 점검용 (센서 토픽에 구독자를 하나씩 더 붙인다) |
| `ros2 topic echo /scan` | 10.4 % | 쓰지 않는다 |

Jetson 에서는 위 5번의 가정대로면 3 ~ 10 배다 (**추정**). 즉 `watch` 는 코어의 1.5 ~ 5 %, `probe` 는 17 ~ 57 %. `tegrastats` 와 `htop` 의 비용은 PC 에서 잴 수 없었다.
`watch` 가 보는 값은 `tegrastats` 와 겹친다 (CPU, 메모리, 온도, GPU 부하). GPU 부하 파일의 위치는 보드마다 달라서, `watch` 줄에 `gpu` 칸이 안 보이면 `tegrastats --interval 1000` 을 같이 띄운다.

## 8. 빼거나 줄인 연산, 남긴 연산

| 항목 | 한 일 | 근거 (PC 실측) |
|---|---|---|
| 스캔 30 Hz·속도 50 Hz 를 메시지마다 콜백으로 받기 | 뺌: 틱에서 가장 새 것만 꺼냄 | 4.6 % → 1.0 % |
| 시뮬레이션에서 1280×720 JPEG 전체 디코드 | 줄임: 절반 크기로 바로 디코드 | 영상 준비 5.9 → 2.2 ms |
| PyTorch 와 학습 코드를 차에 올리기 | 뺌: ONNX 파일 + ONNX Runtime 만 | 차에 필요한 것은 `models/` 52 MB 와 `pydeps` 52 MB |
| 신호등 가드용 스레드, 추론 스레드 대기(spin) | 두지 않음 | 작은 모델은 한 스레드, 틱 안에서 차례로 |
| 상태 토픽 | 2 Hz, 문자열·JSON 없음 | `watch` 0.4 % |
| JPEG 재압축(품질 90) | **남김** | 빼면 조향이 0.1°(작은 CNN) ~ 0.6°(resnet18) 달라지고 resnet18 은 오차 7 % 증가. 비용 0.4 ~ 2 ms |
| 640×360 → 320×180 축소 | 남김 | 0.07 ms. OAK 에서 바로 320×180 을 받는 것은 `car.yaml` 의 `camera_width/height`, `isp_den: 6` 으로 가능하나 실기에서 확인하지 않아 기본은 640×360 |
| `vesc_bridge` 의 50 Hz 콜백 2개 | 그대로 둠 | 5.1 %. Jetson 에서 무거우면 같은 방식으로 줄일 수 있다 (안전 노드라 실측 뒤에 결정) |
| 카메라 30 fps (모델은 10 장만 씀) | 그대로 둠 | 영상 나이를 33 ms 이내로 유지하려는 것. 보드에서 무거우면 `camera_fps` 를 낮춰 볼 수 있다 |

## 9. 실차 기록에 모델을 미리 돌려 본 것 (2026-11-30, PC)

2026-11-25 실차 기록 두 개(지금의 카메라 장착, 레거시 스택이 운전, `~/project/data_processed/20261125_*_drive`)의 카메라·스캔·속도를
drive_core 와 같은 코드로, `car.yaml` 의 설정(스캔의 차체 방향 제외)대로 모델에 넣었다 (`tools/drive_realdata.py`). "같은 방향 비율"은 모델과 실차 조향이 둘 다 3° 넘게 꺾인 판단만 센 것이다. 차는 레거시가 몰았으므로 모델의 답은 주행에 반영되지 않는다 (개루프).

| | `p_core_no_distill` | `resnet18__flip_color` |
|---|---|---|
| 세션 13:49 (데드맨 중 835 판단): 모델 조향과 실제 조향의 상관 / 같은 방향 비율 | +0.62 / 85 % (342개) | +0.46 / 80 % (306개) |
| 세션 14:24 (787 판단): 같은 값 | +0.14 / 66 % (194개) | −0.02 / 64 % (149개) |
| 모델이 낸 속도 (중앙값, 두 세션) / 실제 속도 | 0.51, 0.50 / 0.49, 0.50 m/s | 0.54, 0.57 / 0.49, 0.50 m/s |
| 신호등 가드의 빨간불 확률 (전체 프레임 최대) | 0.000 | 0.000 |

- **모델이 실제 영상에서 차선을 따라간다는 근거로는 약하다.** "같은 방향 비율"은 레거시의 조향이 정답이라는 뜻이 아니어서 100 % 가 될 수는 없지만, 한 세션은 66 % 다.
  시뮬레이션 영상(어두운 배경, 검은 노면)과 실제 영상(밝은 체육관, 회색 매트, 사람)의 차이가 크다: [real_vs_sim_pictures_20261125.png](real_vs_sim_pictures_20261125.png) (위: 실차, 가운데: 시뮬레이션).
  사전학습 백본(resnet18)이 실제 영상에서 더 낫지는 않았다.
- **신호등 가드가 실제 빨간불을 알아보는지는 확인하지 못했다.** 두 기록에서 확률이 한 번도 0 을 벗어나지 않았다 (주황색 콘에도 반응하지 않음). 기록에서 빨간 신호 장면을 찾지 못해 "꺼져 있어서 0"인지 "못 알아봐서 0"인지 알 수 없다. 실차 C 단계에서 직접 본다.
- **LiDAR**: 실제 스캔은 차체가 찍히는 방향(원시각 −58.7…−46.1°, 45.3…56.7°, 중앙값 6 cm)이 있고 시뮬레이션에는 없다. 그대로 두면 작은 모델의 조향이 평균 0.9°(최대 6.4°) 달라져서,
  `car.yaml` 의 `scan_ignore_deg: [-61, -46, 45, 59]` 로 그 방향을 "반사 없음"으로 넣는다 (학습 스캔과 같게). 무효 표시는 실차도 `inf` 였다 (0 이 아님).
  이것은 입력을 학습 때와 같게 만드는 조치이고, 실제 주행이 나아진다는 근거는 아니다: 위 표의 값은 이 처리 전에 +0.61 / 84 %, +0.26 / 70 % (작은 모델)였다.
  환경 차이는 남는다: 체육관은 사방이 벽이라 거리 중앙값 1.9 m, 시뮬레이션은 6.9 m.
- 실제 영상에 맞추려면 실차에서 본 영상이 필요하다. `record:=true` 가 학습 샘플과 같은 모양(`frames.zip` + `samples.npz`)으로 남긴다.

## 10. 보드에 올리기 전에 정할 것

| 항목 | 지금 | 권장 | 이유 |
|---|---|---|---|
| `car.yaml` `vesc_bridge: max_steer_deg` | 28.615 (팀 1112 값) | **26.2** | 모델은 "바퀴 각도"를 낸다. 시뮬레이션은 실측 유효 조향각 26.2°(좌 26.5 / 우 25.9)에 맞춰 학습·평가했다. 28.615 로 두면 같은 명령에 실차 바퀴가 약 8 % 덜 꺾인다 (25° 명령 → 약 22.9°). `SIM_REAL_CALIBRATION.md` 가 "실차 시험 때 다시 정한다"고 남겨 둔 값이라 바꾸지 않았다 |
| `vesc_bridge: cmd_timeout_sec` | 0.2 s | 그대로 두고 `watch` 로 확인 | 명령이 10 Hz 라 한 틱이 100 ms 넘게 밀리면 정지(`CMD_TIMEOUT`) 후 재출발한다. PC 에서는 최대 110 ms. 보드에서 `period max` 가 150 ms 를 자주 넘으면 0.3 s 를 검토 |
| 전원 모드 | 모름 | 최대 성능 모드 | `bench` 첫 줄에 표시된다. 7 W 모드는 코어 수와 클럭이 줄어든다 |
| JetPack / Python | 모름 (`diag_readonly.sh`) | — | `wheels/` 의 파일은 Python 3.10(JetPack 6) 용이다. 3.8(JetPack 5)이면 `tools/install_pydeps.sh --version 1.19.2` (인터넷 필요) |

## 11. 보드에서 잰 것 (2026-11-30, 첫 접속)

보드: Jetson Orin Nano Super 개발 키트, JetPack 6.2.3 (L4T 36.5.2), Ubuntu 22.04, Python 3.10.12, 전원 모드 MAXN_SUPER, 6 코어 최대 1.728 GHz, 메모리 7.4 GB.
접속했을 때 떠 있는 ROS 프로세스와 자동 시작 서비스는 없었다. `~/clean_ws` 를 새로 만들었고, 그 밖의 파일은 읽기만 했다.

| 단계 | 결과 |
|---|---|
| 복사, `import_third_party.sh --force`, `install_pydeps.sh` | 83 MB. 드라이버 원본은 보드의 `f1tenth_ws` 와 `sllidar_frequency_20261109` 에서 복사(124 파일). ONNX Runtime 1.23.2 는 `wheels/` 에서 인터넷 없이 설치. `depthai` 2.33.0.0 은 보드에 이미 있었다 |
| `./build_clean.sh car` | 8 패키지 54 초 |
| `test` / `selftest` / `check` | 94 passed / 25 of 25 / passed (경고: 조이스틱 없음) |
| `bench` (`p_core_no_distill`, CPU 1 스레드) | 한 스텝 중앙값 20.7 ms, 최대 21.0 ms → 예산 30 ms 의 70 %. 답은 PC 와 같음. 연속 실행하면 9.1 ms. 프로세스 CPU 20 %, 메모리 79 MB |
| A 드라이버 (`arm:=false`) | `/scan` 29.5 Hz (2160 개), `/sensors/core` 50.2 Hz, `/commands/*` 발행자 0, 배터리 11.5 V, VESC 펌웨어 6.6 |
| B 카메라 | USB 3, 640×360, 29.96 Hz, 촬영 → 도착 55 ~ 62 ms (95 %: 65 ~ 74 ms). **`orientation: AUTO` 는 위아래가 뒤집힌 영상이었다** → `ROTATE_180_DEG` 로 고침 |
| C 주행 노드, 모터 없음 (아래 설명) | 틱 중앙값 24 ms, 최대 28.5 ms. 명령 10.00 Hz, 간격 최대 110 ms, 늦은 틱 0, 끊긴 틱 0 (394 스텝) |

- **카메라 방향**: 카메라가 차에 거꾸로 달려 있고, 레거시는 장치에서 180° 돌려 쓴다 (`f1tenth_ws/src/lane_detection/config/lane_map.yaml` 의 `rotate_180: true`, `oak_rgb_only.yaml` 의 `ROTATE_180_DEG`).
  `car.yaml` 의 `camera_node:` 와 `drive_core:` 를 `ROTATE_180_DEG` 로 바꾸고 스냅샷으로 확인했다 (바닥이 아래). 화각은 레거시와 같다 (레거시: 1080P 를 장치에서 2/3 → 1280×720, 여기: 1/3 → 640×360, 둘 다 전체 화각).
- **C 는 "모델만 돌려 본" 것이다**: 조이스틱이 연결돼 있지 않아 `vesc_bridge` 는 `DEADMAN` 이었다. 그 상태에서는 drive_core 가 `HOLD` 로 모델을 돌리지 않으므로, drive_core 만 직접 띄워 `follow_bridge_state:=false` 로 돌렸다.
  `vesc_bridge` 는 `arm:=false` (발행자 없음) + `DEADMAN` 이라 모터 명령은 나갈 수 없었다. 데드맨을 눌러 `HOLD → DRIVE` 로 넘어가는 것은 아직 보지 못했다.
- **그때의 CPU** (코어 하나 기준): `drive_core` 30 %, `vesc_bridge` 17 %, `sllidar_node` 10 %, `vesc_driver_node` 3 %, `joy_node` 2 % = 합 64 %. 가장 바쁜 코어 25 ~ 34 %, 온도 48 °C, 남은 메모리 4.1 GB, GPU 0 %.
- **틱이 벤치(20.7 ms)보다 긴 이유**: 스텝 사이에 코어가 클럭을 낮춘다 (`watch` 의 `clock 42 %`). 연속 실행하면 9 ms 인 일을 100 ms 마다 하면 24 ms 가 걸린다. 예산 안이지만 여유는 20 % 다.
  `sudo jetson_clocks` (클럭을 최대로 고정, 재부팅하면 원래대로)로 줄어들 것으로 보지만 **해 보지 않았다** (시스템 설정이라 건드리지 않음).
- **입력의 나이** (모델이 볼 때): 영상 43 ~ 72 ms, 스캔 59 ~ 92 ms (스캔의 시각은 한 바퀴의 시작이라 33 ms 가 더해진 값).
- **감시 도구**: `watch` 는 처음에 코어의 4 % 를 썼고 "코어 하나가 100 %" 라고 잘못 경고했다. 둘 다 고쳤다 (모든 프로세스를 매초 훑던 것을 5 초마다로, 코어 사용률을 실제 시간 기준으로). 고친 뒤 평균 1.9 %, 경고 0.
- **스캔의 차체**: `scan_body_check.py` 는 설정한 두 구간(−56.8…−46.1°, 45.3…57.4°)에 더해 −130…−60° 에서도 0.3 m 안의 물체를 봤다. 차가 사무실 책상·의자 옆에 놓여 있었으므로 주변 물체로 보인다. **주변을 비우고 다시 확인해야 한다.**
- 실내(사무실)에서 모델이 본 영상은 `log/board_C_*/record/` 에 있다 (`seen.png`: 네 장을 이어 붙인 것). 빨간불 확률은 계속 0 이었다.

### 원격으로 띄울 때의 주의

ssh 로 `./run_clean.sh car drivers &` 처럼 백그라운드로 띄운 런치는 `kill -INT` 를 무시한다 (비대화형 셸의 백그라운드 작업은 SIGINT 를 무시한 채 시작된다). 첫 시도에서 드라이버 네 개가 약 3 분 떠 있었다 (`arm:=false`).
끌 때는 노드 프로세스에 직접 SIGINT 를 보내고, 런치에는 SIGTERM 을 보낸다. 터미널에서 직접 띄웠을 때의 Ctrl+C 는 정상이다.

### 차 앞에서 할 일 (순서)

1. 조이스틱을 연결한다 (`ls /dev/input/js*`).
2. `car.yaml` 의 `max_steer_deg` 를 정한다 (10번).
3. 주변을 비우고 `./run_clean.sh car drivers` + `./run_clean.sh car exec python3 tools/scan_body_check.py`.
4. `./run_clean.sh car all record:=true` + `./run_clean.sh car watch`: 데드맨을 누르면 `HOLD → DRIVE`, 떼면 `HOLD`. 트랙 위에서 조향 명령이 차선을 따라가는지, 빨간불 앞에서 `red` 가 오르는지.
5. 바퀴를 띄우고 `./run_clean.sh car all arm:=true max_speed_mps:=0.5` + `./run_clean.sh car estop`.

## 12. 첫 실차 주행 (2026-11-30, `p_core_no_distill`)

`tools/drive_session.sh start arm:=true max_speed_mps:=0.5 max_steer_deg:=26.2 model:=p_core_no_distill`. 사람이 조이패드의 자율주행 키(8+9)를 눌렀다 떼며 구간별로 달렸다.
기록: 보드의 `log/session_20261130_183834/` 와 `log/drive_record_car_20261130_183842/`, PC 사본 `~/car_records/`.

| 항목 | 값 |
|---|---|
| 세션 473 s 중 주행 | 27 구간, 합 41.2 m. 긴 구간은 3.2 ~ 4.9 m (7 ~ 16 s) |
| 데드맨 | 누르면 `HOLD → DRIVE`, 떼면 `DEADMAN` 으로 정지: 모두 정상. 출발은 `BREAKAWAY` 3 틱 뒤 `TRACK` |
| 속도 (상한 0.5 m/s) | 추종 중 목표 평균 0.49, 측정 평균 0.46 m/s, 최대 0.59 m/s. duty 최대 0.082, 모터 전류 최대 47.7 A (출발 때) |
| 조향 | 모델 −23.6 ~ +21.6°, 서보 0.079 ~ 0.892 |
| 틱 | 중앙값 24.6 ms, 한 번 31.7 ms (예산 30). 영상 4.2 + 정책 13.9 + 가드 3.8 ms |
| 입력의 나이 | 영상 57 ms (최대 74), 스캔 100 ms (최대 139) |
| CPU (코어 하나 기준) | `drive_core` 30, `vesc_bridge` 27, `sllidar_node` 11, `vesc_driver_node` 7, `joy_node` 4, `watch` 2. 온도 최대 50 °C, 배터리 11.4 ~ 11.5 V |
| **신호등 가드** | **빨간불 확률 최대 0.002, `RED_STOP` 0 회.** 켜진 빨간 등이 화면을 채운 프레임에서도 0.002 였다 |

- **가드는 실제 빨간 신호등을 알아보지 못한다.** 시뮬레이션 영상으로만 학습한 분류기다. 실차에서는 빨간불 정지가 동작하지 않는다 (사람이 키를 떼어 세웠다).
- **모델이 본 영상으로 본 주행** (PC 의 `from_jetson/stretch_*.png` 로 확인, 차 밖에서 잰 것은 아님): 콘 통로 구간(4.2 ~ 4.5 m)은 네 번 모두 끝의 벽 앞 커브까지 갔고, 신호등으로 가는 직선 구간(3.75 m)은 차선을 따라 신호등 앞까지 갔다.
  신호등을 지난 뒤의 구간은 두 번 모두 매트를 벗어나 사무실 바닥으로 나갔다 (왼쪽으로 +11 ~ +17° 꺾으며). 콘이나 선에 닿았는지는 영상만으로는 알 수 없다.
- **6.7 초 멈춤 1 회**: 주행 중 틱 하나가 6.7 s 걸렸고 `vesc_bridge` 가 0.21 s 에 `CMD_TIMEOUT` 으로 세웠다. 이 세션에서 처음 켠 토픽 기록(`ros2 bag record`, SD 카드에 동기 쓰기)과 주행 노드의 영상 기록이 같은 카드에 쓰고 있었다 (기록만 켠 앞선 시험 두 번, 833 스텝에서는 없었다. 쓰기 호출을 직접 추적한 것은 아니다).
  고친 것: 주행 노드의 기록은 메모리에 모았다가 끝날 때 쓴다 / `vesc_bridge` 는 모터 명령을 먼저 내고 로그를 나중에 쓴다 (전에는 상태가 바뀔 때 로그가 먼저였다) / 두 제어 노드는 자기 로그 파일을 쓰지 않는다 (`--disable-external-lib-logs`).
- 감시 도구는 한 코어가 97 ~ 102 % 인 초를 17 번 보고했다. 그때의 원인은 확인하지 못했다 (토픽 기록 프로세스가 감시 목록에 없었다 → 추가함).
- 조향각은 이번 실행에 `max_steer_deg:=26.2` 를 인자로 주었다 (`car.yaml` 의 28.615 는 그대로).

## 13. GPU 로 돌리기 (2026-11-30, 보드에서 확인)

`resnet18__flip_color` 는 보드의 CPU 로 주기를 못 맞춘다: 한 스텝 1 스레드 192 ms, 4 스레드 79 ms(최대 85), 6 스레드 79 ms(최대 96) / 주기 100 ms.
NVIDIA 의 Jetson 용 ONNX Runtime(GPU)을 clean_ws 안에만 설치해 해결했다. 보드에는 JetPack 의 CUDA 12.6, cuDNN 9.3, TensorRT 10.3 이 이미 있었다.

```bash
cd ~/clean_ws && mkdir -p wheels_gpu
python3 -m pip download --no-deps --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 -d wheels_gpu onnxruntime-gpu    # 1.24.0, 74 MB
tools/install_pydeps.sh --wheel wheels_gpu/onnxruntime_gpu-1.24.0-cp310-cp310-linux_aarch64.whl                       # pydeps 를 GPU 판으로 바꿈 (CPU 실행도 들어 있다)
./run_clean.sh car test                                                                                               # 95 passed
./run_clean.sh car bench --model resnet18__flip_color --providers TensorrtExecutionProvider CUDAExecutionProvider CPUExecutionProvider
tools/drive_session.sh start arm:=true max_speed_mps:=0.5 model:=resnet18__flip_color \
    providers:=TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider
```

| `resnet18__flip_color` | 한 스텝 (중앙값 / 95 %) | PC 답과의 차이 (조향 최대) | 메모리 |
|---|---|---|---|
| CUDA | 27.6 / 28.2 ms | 0.008° | 0.9 GB |
| **TensorRT (FP16)** | **10.8 / 11.4 ms** | 0.10°, 빨간불 판정 불일치 0 | 1.8 ~ 2.0 GB |

TensorRT 는 처음 한 번 엔진을 만든다 (73 s, `models/<이름>/trt_cache/` 에 23 MB). 그 뒤 시작은 4 s. 설치 파일은 PC 의 `D:\SIMULATION\DATA\car_runs\20261130\` 에도 받아 두었다.
같은 설치로 1번 모델(CPU)의 답과 시간은 그대로였다 (21.3 ms, PC 와 동일).

## 14. 두 번째 실차 주행과 원인 분석 (2026-11-30)

`resnet18__flip_color`, TensorRT, 같은 설정(0.5 m/s, `max_steer_deg:=26.2`): 세션 459 s, 19 구간, 합 12.3 m. 틱 중앙값 14.0 ms(최대 17.0), 늦은 틱 0, `CMD_TIMEOUT` 0, 6.7 s 멈춤 같은 것은 없었다 (11번·12번의 수정이 들어간 첫 주행).
모델이 명령한 조향각은 최대 16.6°, 빨간불 확률은 최대 0.000.

현장 관찰 (운전자): **회전 구간 성공 0 %**, 지그재그는 통과하지 못함, 직선에서 차선을 벗어난 경우도 있음. 기록 영상이 끊긴 듯 보이는 곳은 사람이 차를 돌려 놓은 곳이다.

분석 (스크립트·그림·요약은 `D:\SIMULATION\DATA\car_runs\20261130\analysis\`):

| 물음 | 결과 |
|---|---|
| 명령한 만큼 차가 돌았나 | 스캔 두 장을 맞춰 잰 실제 회전 속도 = 명령 조향각으로 계산한 값의 1.00 ~ 1.04 배 (1번 모델, 명령 0.2 s 뒤, 상관 0.95). **서보·조향 설정 문제가 아니다** |
| 명령한 조향각의 크기 | 1번: 15° 이상이 13 %, 2번: 1 % (최대 16.6°). 시뮬레이션의 지그재그·급커브에서 선생님은 25° 까지 쓰고 15° 이상이 29 ~ 44 % |
| 커브에서 유지한 시간 | 시뮬레이션 급커브는 15° 이상을 한 번에 1.9 s 유지한다. 실차 1번: 구간별 중앙값 0.4 s, 2번: 0.0 s (한 구간에서 차가 돈 각도 최대 14°) |
| 커브에서 일어난 일 | 차선의 곡선이 보이면 +14 ~ +19° 로 꺾기 시작하고, 0.5 s 쯤 뒤 화면에 벽과 바닥만 남으면 0° 근처로 돌아간다 |
| LiDAR 탓인가 | 기록된 입력에서 스캔만 없애면 1번의 조향은 오히려 줄어든다 (15° 이상 13 % → 7 %) |
| 방의 모습(밝은 벽, 회색 매트) 탓인가 | 지평선 위를 시뮬레이션 하늘로 바꾸고 바닥을 어둡게 해도 1번은 나아지지 않았다. 이런 단순한 보정으로는 풀리지 않는다 |

결론: 차는 명령한 만큼 돈다. 모델이 실제 장면에서 내는 조향이 작고 커브 도중에 유지되지 않는다. 신호등 가드와 같은 종류의 문제(시뮬레이션 영상으로만 학습)이며, 실제 영상으로 학습해야 한다.
같은 실제 입력에서 2번 모델이 1번보다 조향을 더 작게 낸다 (95 %: 12.4° 대 18.3°).

## 15. 시뮬레이션의 무엇이 달라서였나 (2026-11-30 저녁, PC + Unity)

물음 두 가지: 2번 모델이 커서 늦었나, 그리고 학습 데이터를 만든 시뮬레이션의 어떤 설정이 실제와 달라서 조향이 약했나.
스크립트·그림·표 전체는 `D:\SIMULATION\DATA\car_runs\20261130\analysis\` (`README.md` 의 뒤쪽 절).

**2번 모델은 늦지 않았다.** 세션 기록(bag)에서: 명령 간격 중앙값 100.0 ms, 99 % 가 114.0 ms 이하, 120 ms 를 넘긴 것 380 번 중 3 번, 틱 14.0 ms, 늦은 틱 0. 1번 모델(99 % 122.6 ms, 983 번 중 26 번)보다 고르다. 차가 멈춘 것은 모두 운전자가 데드맨을 놓은 것이다.
크기가 문제가 되는 것은 CPU 로 돌릴 때뿐이다 (보드 CPU 79 ~ 192 ms; PC 에서도 한 스레드 58 ms 로 돌리면 시뮬레이션에서 콘 1 개를 건드린다).

**원인은 도로의 밝기다.** 시뮬레이션 학습 영상의 도로는 검정(화소값 7), 실제 매트는 회색(118 ~ 145). 차선과 도로의 대비가 26 배 대 1.9 배.

| 시험 (시뮬레이션에서, 한 가지만 실제처럼) | 1번 `p_core_no_distill` | 2번 `resnet18__flip_color` |
|---|---|---|
| 기록에 다시 실행: 급커브에서 남는 조향 (선생님 대비), 그대로 | 99 % | 97 % |
| 도로를 회색 130 으로 | 21 %, 31 % 는 반대쪽 | 45 % |
| 지평선 위를 실제 방으로 | 86 % | 89 % |
| 콘을 주황으로 / 전체를 밝게 | 98 / 96 % | 96 / 85 % |
| 스캔을 실제 방의 것으로 | 97 % | 85 % |
| Unity 폐루프: 그대로 | 한 바퀴 61.3 s, 접촉 0 | 62.2 s, 접촉 0 |
| 도로 회색 60 | 63.0 s, 콘 1 개 접촉, 차선 이탈 7.9 s | 완주 못 함 (19.6 s 에 이탈) |
| 도로 회색 130 | 완주 못 함: 빨간불 통과, 첫 커브에서 이탈 (20.7 s) | 완주 못 함 (16.6 s 에 이탈) |
| 도로 회색 130 + 실제 방 | 완주 못 함 (15.3 s 에 이탈) | 완주 못 함 (17.7 s 에 이탈) |
| 카메라를 실제 장착대로 (1.9° 숙임, 높이 0.21 m) | 59.8 s, 콘·터널 접촉, 차선 3 번, 정지선 밟음 | - |
| 속도 상한 0.5 m/s + 스캔의 차체 방향 제외 | 71.7 s, 접촉 0 | - |

회색 130 + 실제 방을 같이 넣으면 모델이 내는 조향의 크기가 실차 기록과 같아진다 (전체 조향의 95 %: 1번 17.9° 대 실차 18.4°, 2번 12.3° 대 12.5°).
도로 밝기는 30 까지는 영향이 없고 45 부터 줄어든다 (`road_grey.png`).

원인이 아닌 것: LiDAR 주변(방이 좁아도 조향은 그대로), 콘의 색, 속도 상한, 스캔의 차체 제외, 영상·스캔의 나이, 조향 기구.
두 번째 원인: 카메라 장착. 오늘 실제 영상의 소실점은 시뮬레이션보다 4 ~ 6 행 아래(약 1.2° 덜 숙임), 차선 폭은 0.94 배. 완주는 하지만 콘·터널·정지선의 정밀도가 깎인다.
실제 영상을 반대로 바꿔서(매트를 검정으로) 되살아나지는 않는다: 실제에는 매트 밖 흰 바닥, 매트가 빠진 자리, 가까운 벽이 같이 있다.

다음 모델이 차에 가기 전에 통과해야 할 것 (차 없이 PC 에서): `sim_look_relay.py grey=130+room` 을 건 폐루프 한 바퀴. 지금의 두 모델은 통과하지 못한다.

2026-12-01: Unity 장면 자체를 실제 밝기로 바꿀 수 있게 했다 (`real_car.json` 의 `road_grey`, `exposure_ev`; `SIM_REAL_CALIBRATION.md` 맨 아래 "도로의 밝기").
`road_grey` 60, `exposure_ev` 3 이면 카메라 영상의 도로·차선·옆 바닥·지평선 위 밝기가 실제(118 ~ 145 / 252 / 132 ~ 136 / 143 ~ 146)와 맞고(118 / 245 / 124 / 143),
그 장면에서 `p_core_no_distill` 은 실차처럼 실패한다 (빨간불 통과, 13.5 s 에 코스 이탈). 중계 없이 같은 합격 시험을 할 수 있다:

    python3 tools/teach/unity_setting.py road_grey=60 exposure_ev=3 && tools/drive_sim_test.sh <모델> 70

## 16. 조향 지연 탓인가, 그리고 밝게 만든 묶음의 문제 (2026-12-01)

물음 (사용자): 지그재그처럼 좌우를 번갈아 꺾을 때의 서보 지연이 시뮬레이션과 달라서 콘 구간을 못 달린 것 아닌가. 콘은 화면에 보였으니 바닥색과 무관할 것이다.
스크립트·그림·표: `D:\SIMULATION\DATA\car_runs\steer_response\` (`README.md`).

| 물음 | 결과 |
|---|---|
| 실차의 조향은 얼마나 늦나 | 서보 명령과 자이로가 같이 있는 실차 기록 전부 (8/24 ~ 11/25, 급변 79 번, 좌 ↔ 우 완전 반전 4 번): 지연 75 ~ 80 ms + 170 °/s. 완전 반전은 명령 뒤 0.39 s 에 끝난다 |
| 시뮬레이션은 | 학습 주행의 녹화에서 재면 70 ms + 200 °/s. 큰 반전에서 실차보다 30 ms 빨랐다 (작은 변화는 5 ms). `real_car.json` 을 170 °/s, 지연 0.06 으로 고쳤다 (`SIM_REAL_CALIBRATION.md` "조향 반응 재확인") |
| 11/30 콘 구간에서 그 차이가 문제였나 | 아니다. 콘이 보인 구간(1번 30 s, 2번 13 s)에서 모델의 명령은 95 % 가 12° 이하, 0.3 s 사이의 변화가 최대 13° (초당 43°), 좌우 전환은 구간당 0 ~ 1 번. 서보 한계에 닿는 명령이 없었다. 시뮬레이션 주행자는 같은 종류의 구간에서 ±21 ~ 25°, 좌우 전환 4 번 |
| 콘이 보이면 바닥색은 상관없나 | 아니다. 시뮬레이션 콘 구간 기록에서 콘은 그대로 두고 바닥만 회색 130 으로 바꾸면 지그재그의 조향이 67 % (1번), 56 % (2번) 로 준다. 콘만 주황으로 바꾸면 그대로 (100 %, 96 %) |
| 그것으로 다 설명되나 | 아니다. 1번의 콘 통로는 바닥색에 영향받지 않는데 (98 %) 실제 통로에서는 약했다. 실제 통로는 주황 콘 수십 개가 두 줄로 늘어선 모습이고 배경이 밝은 방이다 |

같은 날 알게 된 것: 새벽에 만든 `Data--*_Bright` 묶음은 쓰지 않는다. 영상 전체를 +2 ~ 4 EV 밝힌 탓에 터널 안 바닥이 208 (밖 156) 로 나왔다 (사용자 지적).
차선 바닥의 재질만 몇 가지 색으로 바꾸고 노출은 고정하는 방식으로 다시 만든다 (`tools/teach/README.md` 의 "`--floor`", `SIM_REAL_CALIBRATION.md` 의 "바닥 색상 경우").

## 17. RLPD 모델 `rlpd_bright_61552_c4` 올리기 (2026-12-03 PC 에서 준비. 보드에서는 아직 하지 않음)

앞의 두 모델과 입력이 다른 모델이다 (yaw rate, 직전 행동, 기억 256, uint8 영상: `drive_core/README.md` "RLPD 액터"). 명령은 같고 `model:=rlpd_bright_61552_c4` 로 고른다.
yaw rate 는 OAK 의 자이로에서 읽는다 (`car.yaml` 의 `yaw_rate_source: oak`, 카메라와 같은 장치, ROS 토픽 없음).

| PC 에서 확인한 것 | 값 |
|---|---|
| 단위시험 (`./run_clean.sh sim test`) | 136 passed (앞의 두 모델의 기록 답 포함) |
| 원본 PyTorch 코드와 대조 (기록 주행 5개, 1,488 스텝, 빨간불 대기·재출발 230 스텝 포함) | 조향 최대 0.00005°, 속도 0.000002 m/s |
| `bench` (CPU 1 스레드) | 한 스텝 20.5 ms (95 %: 23.0), 답 `SAME` |
| 노드 전체 (`tools/drive_replay.sh`, 6 회) | 틱 중앙값 22 ~ 26 ms, 5 회는 최대 30 ~ 33 ms·늦은 틱 0, 1 회는 290 ms 틱 한 번 (다시 나오지 않음) |
| 기록 주행의 자이로 부호 | −(자이로 y) 가 왼쪽 회전에서 양수 (명령한 회전과 상관 0.85) |

보드에서만 확인되는 것: GPU 에서의 시간과 답 (3), 실제 OAK 에서 자이로가 열리는지와 축·부호 (4).

```bash
# 1. PC(WSL): 2번의 rsync 줄에 -n --itemize-changes 를 붙여 목록을 보고, 그다음 -n 없이 보낸다
#    (2026-11-30 복사 이후 바뀐 파일 35개: 이 모델 폴더 20 MB, drive_core, camera/frame_source.py, car.yaml, 런치, 도구, 문서)
# 2. Jetson: 빌드와 시험
cd ~/clean_ws
./build_clean.sh car
./run_clean.sh car test                       # failed 0 (clean_drive + clean_drivers 는 80 개. 보드에 남은 옛 clean_sim 시험이 더해진다)
# 3. 이 보드가 이 모델을 감당하는가 (차·카메라 불필요. TensorRT 는 처음에 엔진을 만드느라 1 ~ 2 분)
./run_clean.sh car bench --model rlpd_bright_61552_c4 --providers TensorrtExecutionProvider CUDAExecutionProvider CPUExecutionProvider
#    `-> OK` 와 `SAME` 이 아니면 차례로:
./run_clean.sh car bench --model rlpd_bright_61552_c4 --providers TensorrtExecutionProvider CUDAExecutionProvider CPUExecutionProvider --no-fp16
./run_clean.sh car bench --model rlpd_bright_61552_c4 --providers CUDAExecutionProvider CPUExecutionProvider
# 4. 자이로의 축과 부호 (차 앞에서. 다른 프로세스가 OAK 를 쓰고 있지 않아야 한다). 시키는 대로 차를 손으로 왼쪽으로 돌린다
./run_clean.sh car exec python3 tools/gyro_check.py          # `-> OK` 여야 한다. WRONG SETTING 이면 그 줄이 말하는 대로 car.yaml 을 고친다
# 5. 주행 노드, 모터 명령 없음 (4번 표의 C). 3 에서 통과한 providers 를 쓴다 (FP16 을 껐다면 fp16:=false 도)
./run_clean.sh car all record:=true model:=rlpd_bright_61552_c4 providers:=TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider
./run_clean.sh car watch                      # 다른 터미널
# 6. 바퀴를 띄우고, 그다음 바닥 (4번 표의 D, E)
tools/drive_session.sh start arm:=true max_speed_mps:=0.5 model:=rlpd_bright_61552_c4 \
    providers:=TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider
tools/drive_session.sh stop
```

| 단계 | 통과 기준 |
|---|---|
| 3 | 마지막 줄 `-> OK` (한 스텝 30 ms 이내), `1 answers` 가 `SAME` |
| 4 | `-> OK`. 정지 때 yaw rate 가 ±0.02 rad/s 안 (학습 때 넣은 치우침의 한계) |
| 5 | 시작 로그에 `yaw rate for the model: -y of the OAK's gyro at 100 Hz`, 카메라 줄에 `gyro of IMU …`. 데드맨을 누르면 `HOLD → DRIVE`, 10 초 보고 줄의 `yaw rate` 가 차를 왼쪽으로 돌릴 때 양수. `watch` 의 틱 최대 30 ms 이내, `late` 0 |

- 자이로가 오지 않으면 `WAIT_INPUTS (no … yaw rate yet)`, 끊기면 `STALE` 로 서 있는다 (속도 0).
- 빨간불에서는 가드가 차를 세우고(조향 0, 속도 0) 정책은 돌지 않는다. 초록이 되면 빈 기억으로 다시 출발한다 (학습 환경과 같다). 가드가 실제 신호등을 알아보지 못하는 것은 12번 그대로다.
- `max_speed_mps:=0.5` 로 자르면 모델이 낸 속도(최대 1.1 m/s)보다 측정 속도가 낮게 들어간다. 모델의 `prev_action` 은 자르기 전의 자기 명령이다.
- 학습 환경에는 센서 지연이 없었다. 실차의 영상·스캔은 40 ~ 90 ms 늦다 (11번).

## 18. BC-JEPA 실차 추가학습 모델 올리기 (2026-12-04 PC 에서 준비. 보드에서는 아직 하지 않음)

`Model--BC-JEPA` 의 실차 추가학습 실행 4개에서 백본마다 `jepa_last.pt` 를 `tools/model_export/export_bcjepa.py` 로 내보냈다
(`*_selected_real` = 원본 + 좌우 반전, `*_selected_real_aug8` = 거기에 가림·이동·색 강화를 더한 8가지 보기).
`models/camera_lidar/` 와 `models/camera/` 로 나눠 두었고, 모델은 경로로 고른다: `model:=camera/convnext_aug8`.
17번의 RLPD 모델과 같은 `interface: action` 이라 보드에는 모델 폴더만 있으면 된다 (새 코드 없음). 시뮬레이터 주행 시험은 하지 않았다.

| `model:=` | 입력 | 백본 | 실차 추가학습 | 에폭 | 파라미터 | policy.onnx |
|---|---|---|---|---:|---:|---:|
| `camera_lidar/convnext_aug8` | 카메라 + LiDAR | convnext_nano | 8가지 보기 증강 | 3 | 15.4 M | 61.9 MB |
| `camera_lidar/convnext_real1204` | 카메라 + LiDAR | convnext_nano | 원본 + 반전 | 5 | 15.4 M | 61.9 MB |
| `camera_lidar/regnety_aug8` | 카메라 + LiDAR | regnety_016 | 8가지 보기 증강 | 2 | 10.8 M | 43.4 MB |
| `camera_lidar/regnety_real1204` | 카메라 + LiDAR | regnety_016 | 원본 + 반전 | 8 | 10.8 M | 43.4 MB |
| `camera_lidar/resnet18_aug8` | 카메라 + LiDAR | resnet18.a1_in1k | 8가지 보기 증강 | 6 | 11.6 M | 46.6 MB |
| `camera_lidar/resnet18_real1204` | 카메라 + LiDAR | resnet18.a1_in1k | 원본 + 반전 | 8 | 11.6 M | 46.6 MB |
| `camera_lidar/scratch_aug8` | 카메라 + LiDAR | legacy_scratch | 8가지 보기 증강 | 1 | 0.5 M | 2.1 MB |
| `camera_lidar/scratch_real1204` | 카메라 + LiDAR | legacy_scratch | 원본 + 반전 | 1 | 0.5 M | 2.1 MB |
| `camera/convnext_aug8` | 카메라 | convnext_nano | 8가지 보기 증강 | 3 | 15.2 M | 61.0 MB |
| `camera/convnext_real1204` | 카메라 | convnext_nano | 원본 + 반전 | 7 | 15.2 M | 61.0 MB |
| `camera/regnety_aug8` | 카메라 | regnety_016 | 8가지 보기 증강 | 2 | 10.6 M | 42.5 MB |
| `camera/regnety_real1204` | 카메라 | regnety_016 | 원본 + 반전 | 8 | 10.6 M | 42.5 MB |
| `camera/resnet18_aug8` | 카메라 | resnet18.a1_in1k | 8가지 보기 증강 | 7 | 11.4 M | 45.8 MB |
| `camera/resnet18_real1204` | 카메라 | resnet18.a1_in1k | 원본 + 반전 | 7 | 11.4 M | 45.8 MB |
| `camera/scratch_real1204` | 카메라 | legacy_scratch | 원본 + 반전 | 7 | 0.3 M | 1.3 MB |

| PC 에서 확인한 것 | 값 |
|---|---|
| 원본 PyTorch 코드와 대조 (기록 주행 3개, 766 스텝: 시뮬 한 바퀴 300, 빨간불 주행 166, 12/03 실차 기록 300) | 15개 모두 조향 최대 0.00015°, 속도 0.00001 m/s 이내 |
| `check.npz` | 12/03 실차 기록의 120 ~ 167 번째 스텝 (보드의 `bench` 가 이 답과 비교한다) |

모델이 받는 것 (`spec.yaml`): 영상 320x180 (JPEG 왕복 없음), 속도 m/s, yaw rate rad/s (왼쪽 양수, OAK 자이로), LiDAR 는 1도마다 가장 가까운 반사 360개,
5 cm 미만과 뒤쪽 ±60° 는 무반사 (실차 학습 자료와 같다). 카메라 모델은 LiDAR 값을 받기만 하고 쓰지 않는다.
가드는 `p_core_no_distill` 의 것이고 정책을 멈추지 않는다 (`policy_waits: false`).

```bash
# 1. PC(WSL): 보낼 목록을 보고, 그다음 보낸다 (모델 폴더만. 보드의 다른 것은 건드리지 않는다). 묶음 이름을 주면 그 안의 모델 전부
cd ~/clean_ws
tools/model_export/send_models.sh <user>@<jetson> camera camera_lidar
tools/model_export/send_models.sh --send <user>@<jetson> camera camera_lidar
#    한 개만:  tools/model_export/send_models.sh --send <user>@<jetson> camera/convnext_aug8
# 2. Jetson: 이 보드가 이 모델을 감당하는가 (차·카메라 불필요. TensorRT 는 처음에 엔진을 만드느라 몇 분)
cd ~/clean_ws
./run_clean.sh car bench --model camera/convnext_aug8 --providers TensorrtExecutionProvider CUDAExecutionProvider CPUExecutionProvider
#    `-> OK` 와 `SAME` 이 아니면 차례로:
./run_clean.sh car bench --model camera/convnext_aug8 --providers TensorrtExecutionProvider CUDAExecutionProvider CPUExecutionProvider --no-fp16
./run_clean.sh car bench --model camera/convnext_aug8 --providers CUDAExecutionProvider CPUExecutionProvider
# 3. 주행 노드, 모터 명령 없음 (4번 표의 C). 2 에서 통과한 providers 를 쓴다
./run_clean.sh car all record:=true model:=camera/convnext_aug8 providers:=TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider
./run_clean.sh car watch                      # 다른 터미널
# 4. 바퀴를 띄우고, 그다음 바닥 (4번 표의 D, E)
tools/drive_session.sh start arm:=true max_speed_mps:=0.5 max_steer_deg:=26.2 model:=camera/convnext_aug8 \
    providers:=TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider
tools/drive_session.sh stop
```

| 단계 | 통과 기준 |
|---|---|
| 2 | 마지막 줄 `-> OK` (한 스텝 30 ms 이내), `1 answers` 가 `SAME` |
| 3 | 시작 로그에 `yaw rate for the model: -y of the OAK's gyro at 100 Hz`. `watch` 의 틱 최대 30 ms 이내, `late` 0 |

- `*_real1204` 를 12/02 를 빼고 학습해 12/02 기록으로 잰 조향 오차 (열린 고리, 조향 0 고정이면 6.51°): 카메라는 convnext 3.75° · scratch 4.20° · resnet18 4.24° · regnety 4.40°,
  카메라 + LiDAR 는 regnety 4.36° · scratch 4.66° · convnext 4.92° · resnet18 5.14°. 시뮬만 학습한 모델은 6.0 ~ 7.8°. `*_aug8` 은 같은 방식으로 재지 않았다.
- 가드는 12/03 실차 주행 563 스텝에서 한 번도 서지 않았다 (빨간불 확률 최대 0.00008). 실제 신호등을 알아보는지는 확인되지 않았다 (12번 그대로).
- 12/03 의 RLPD 모델은 LiDAR 로 주변을 보고 조향해 차선을 벗어났다. 이 모델의 LiDAR 인코더는 2.5 m 안, 좌우 0.7 m 안, 앞쪽 270° 만 본다.
