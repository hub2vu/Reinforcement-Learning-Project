# tools/dataset — 실차 기록을 쓸 수 있는 형태로 가공

원본(`~/project/data`)은 읽기만 하고, 결과는 `~/project/data_processed/<세션 이름>/` 에 쓴다.
전체 세션 목록과 품질 메모는 `~/project/data_processed/CATALOG.md`.

| 파일 | 역할 |
|---|---|
| `bag_reader.py` | rosbag2(sqlite3)을 읽기 전용(immutable)으로 열어 메시지를 꺼낸다 |
| `export_streams.py` | 센서·구동 토픽을 스트림별 표로 만든다 (레거시 내부 토픽은 내보내지 않음) |
| `sync_table.py` | 모든 스트림을 카메라 프레임 시각에 맞춘 표 하나로 만든다 |
| `convert_recording.py` | 실행 파일. 레거시 `--record` 세션 하나를 변환한다 |

## 실행

```bash
cd ~/clean_ws
./run_clean.sh sim exec python3 tools/dataset/convert_recording.py \
    <.../recording 폴더> ~/project/data_processed/<세션 이름> --source "<출처 설명>"
```

`run_clean.sh` 를 거치는 이유는 `vesc_msgs` 메시지 형식이 clean_ws 빌드에 있기 때문이다.

## 결과물

| 파일 | 내용 |
|---|---|
| `meta.json` | 출처, 길이, 스트림별 개수·주기·최대 공백, 검사 결과, 내보내지 않은 토픽 목록 |
| `duty.csv` | `/commands/motor/duty_cycle` (명령) |
| `servo.csv` | `/commands/servo/position` (명령, 0.455 = 중앙, 0.0 = 좌, 0.94 = 우) |
| `vesc.csv` | `/sensors/core`: ERPM, 속도 [m/s] (= ERPM / 4614), 적용 duty, 전류, 전압, 타코 |
| `joy.csv` | `/joy`: `deadman` (버튼 8+9), `buttons_bits` (비트 i = 버튼 i), 축 값 |
| `imu.csv` | `/oak/imu/data`: 자이로 [rad/s], 가속도 [m/s²]. 센서 원래 축 그대로 |
| `scan.npz` | `/scan`: `ranges` (스캔 수 × 샘플 수, float32), `t`, `t_ns`, `angle_min`, `angle_increment` 등 |
| `camera/camera.mjpeg` | 원본 JPEG 바이트 그대로 (다시 인코딩하지 않음) |
| `camera/frames.csv` | 프레임 번호 ↔ 촬영 시각, 파일 안 위치(`offset`, `size`) |
| `synced.csv` | 카메라 프레임마다 한 줄: 그 시각의 duty, 서보, 속도, IMU, 가장 가까운 스캔 번호 |

프레임 한 장 읽기: `frames.csv` 의 `offset` 으로 이동해 `size` 바이트를 읽고 `cv2.imdecode` 한다.
LiDAR 각도: 샘플 i 의 각도 = `angle_min + i * angle_increment`. 원시 각도 0 은 차량 **뒤쪽**이다 (센서가 뒤로 장착됨).

## 시간 축

- `t_ns`: ROS(유닉스) 시각, 나노초. 메시지 헤더의 측정 시각을 쓰고, 헤더가 없으면(duty, servo) 수신 시각을 쓴다.
- `t`: 그 세션의 첫 데이터부터 잰 초. 모든 파일이 같은 0 점을 쓴다 (`meta.json` 의 `start_unix_ns`).
- 카메라 프레임 시각은 `frames.jsonl` 의 촬영 시각(`capture_ros_ns`)이다. 수신 시각이 아니다.

## `synced.csv` 맞춤 규칙

| 종류 | 열 | 규칙 |
|---|---|---|
| 명령, 데드맨 | `duty`, `servo`, `deadman` | 프레임 시각 이전의 마지막 값 (유지) |
| 측정값 | `speed_mps`, `voltage_v`, `gyro_*`, `accel_*` | 앞뒤 두 샘플 사이 선형 보간 |
| LiDAR | `scan_index`, `scan_dt_ms` | 시각이 가장 가까운 스캔의 번호와 시간 차. 100 ms 넘게 떨어지면 빈칸 |
| 공백 표시 | `vesc_gap_ms` | 그 프레임 앞뒤 VESC 샘플 사이 간격 (크면 그 구간 속도는 보간값) |

스트림의 시간 범위 밖은 빈칸이다. 값을 지어내지 않는다.
