# unity_link

노드가 아니다. 수신부(`receiver/`)와 시뮬레이션 노드들이 같이 쓰는 코드를 한 곳에 둔 폴더다.

| 파일 | 역할 |
|---|---|
| `frames.py` | 소켓 위의 프레임 형식: 길이 4바이트 + JSON 한 줄 (+ 줄바꿈 + 바이트 덩어리) (ROS 없음) |
| `server.py` | 노드 쪽 소켓. 노드가 열고 수신부가 접속한다. `poll()` 은 기다리지 않는다 (ROS 없음) |
| `timing.py` | 실차 센서의 지연과 주기 재현: `DelayLine`, 기록된 발행 간격 읽기, 타임스탬프 (ROS 없음) |
| `recorded_qos.py` | 실차 기록의 센서 토픽 QoS (reliable, depth 10) |

- 소켓 위치: `~/.cache/f1tenth-sim/` 의 `lidar.sock`, `oak.sock`, `joystick.sock`, `vesc.sock` (노드마다 하나)
- 카메라 영상과 LiDAR 배열 같은 큰 데이터는 JSON 에 넣지 않고 바이트 그대로 뒤에 붙인다.
  JSON 줄에는 종류, 차량 번호, 도착 시각 같은 작은 값만 들어간다
- 쓰는 곳: `sim_lidar`, `sim_oak`, `sim_joystick`, `unity_vesc`, `receiver`
- 시험: `test/unity_link/`
