# sim_oak

시뮬레이션에서 실차 OAK 카메라 자리에 서는 노드. Unity 전방 카메라의 JPEG 를 실차 카메라 토픽으로 내보낸다.
켜 두면 OAK 의 IMU 토픽도 낸다.

| 파일 | 역할 |
|---|---|
| `node.py` | ROS 배선: 소켓 읽기, 영상·IMU 발행, 타이머 하나 |
| `oak_format.py` | 실차 드라이버의 형식 문자열, IMU 축 방향, JPEG 크기 읽기 (ROS 없음) |

- 입력: 수신부가 `~/.cache/f1tenth-sim/oak.sock` 으로 보내는 JPEG, 각속도, 가속도
- 출력 토픽: `/oak/rgb/image_raw/compressed` (sensor_msgs/CompressedImage, 1280×720).
  `publish_imu: true` 일 때 `/oak/imu/data` (sensor_msgs/Imu) 도 낸다
- **영상을 풀지 않는다.** Unity 가 만든 JPEG 를 그대로 싣는다. Unity 카메라가 이미 실차 렌즈·위치로 맞춰져 있어
  다시 그릴 것이 없다. 크기가 설정과 다르면 경고만 낸다
- 타임스탬프는 Unity 가 그린 시각, 발행은 그보다 `rgb_latency_sec` (64.5 ms) 뒤. 실차 기록에서 잰 값이다
- 타이머는 카메라 자체의 시계 하나(`image_rate_hz` 30). 틱마다 가장 새 영상 하나만 낸다
- 파라미터: `clean_bringup/config/sim_sensors.yaml` 의 `sim_oak:` 절
- 시험: `test/sim_oak/`
- CPU: 코어 하나의 2.2 % (2026-12-02, 이 PC, Unity 초당 21 메시지, IMU 꺼짐). 예산 5 %

## IMU

실차 OAK 의 IMU 는 방위(절대각)를 주지 않는다. 각속도와 가속도만 준다. 이 차에 달린 방향에서
`imu x = 차 왼쪽, y = 아래, z = 뒤` 이고, 차의 요 레이트(좌회전 +)는 `−(angular_velocity.y − 치우침)` 이다.

기본은 꺼 둔다 (`publish_imu: false`): 아직 이 토픽을 읽는 노드가 없다. 켜면 Unity 메시지마다 샘플 하나가
나온다 (초당 약 20~30개. 실차 드라이버는 250 Hz 였다). 한 틱(33 ms) 안에서 읽으므로 그만큼 늦을 수 있다.
