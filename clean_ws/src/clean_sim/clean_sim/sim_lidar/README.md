# sim_lidar

시뮬레이션에서 실차 LiDAR 드라이버(`sllidar_node`) 자리에 서는 노드. Unity 의 LiDAR 를 실차 `/scan` 과 같은
배치, 같은 주기, 같은 지연으로 내보낸다.

| 파일 | 역할 |
|---|---|
| `node.py` | ROS 배선: 소켓 읽기, `/scan` 발행, 타이머 하나 |
| `scan_layout.py` | Unity 샘플 → 실차 기록의 배치(2160개, −π..π, 뒤쪽 가림) 로 옮기기 (ROS 없음) |

- 입력: 수신부가 `~/.cache/f1tenth-sim/lidar.sock` 으로 보내는 Unity 거리 배열
- 출력 토픽: `/scan` (sensor_msgs/LaserScan, 2160 샘플, 프레임 `laser`)
- 타임스탬프는 Unity 가 잰 시각, 발행은 그보다 `latency_sec` (33.7 ms) 뒤. 실차 기록에서 잰 값이다
- 타이머는 센서 자체의 시계 하나(`publish_rate_hz` 29.87). 틱마다 가장 새 Unity 스캔 하나만 낸다.
  Unity 에 새 스캔이 없으면 그 틱은 아무것도 내지 않는다
- 세기(intensity)는 Unity 가 상수(47)만 보내므로 받지 않고 `default_intensity` 로 채운다
- 파라미터: `clean_bringup/config/sim_sensors.yaml` 의 `sim_lidar:` 절
- 시험: `test/sim_lidar/`
- CPU: 코어 하나의 3.8 % (2026-12-02, 이 PC, Unity 초당 21 메시지). 예산 5 %

Unity 쪽 LiDAR 배치(−180..180°, 0.1667°)는 Unity 의 `real_car.json` 이 정하고, Unity 가 매 메시지에 알려 준다.
`unity_*_deg` 파라미터는 그 값이 오지 않을 때만 쓴다.
