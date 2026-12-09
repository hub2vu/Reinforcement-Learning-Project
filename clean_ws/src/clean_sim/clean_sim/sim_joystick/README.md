# sim_joystick

시뮬레이션에서 실차 `joy_node` 자리에 서는 노드. Unity 창의 키보드 입력을 실차 `/joy` 와 같은 모양으로 내보낸다.
Game 뷰에서 Q+E 를 누르고 있으면 데드맨(버튼 8+9)이다.

| 파일 | 역할 |
|---|---|
| `node.py` | ROS 배선: 소켓 읽기, `/joy` 발행, 타이머 하나 |
| `input_state.py` | Unity 값 → 축 8개·버튼 24개 배치, 입력이 끊기면 중립 (ROS 없음) |
| `bag_intervals_drive30s_193809.json` | 실차 `joy_node` 가 `/joy` 를 낸 간격 기록 (평균 46.5 Hz, 최대 101 ms 쉼) |

- 입력: 수신부가 `~/.cache/f1tenth-sim/joystick.sock` 으로 보내는 축, 버튼, 활성 여부
- 출력 토픽: `/joy` (sensor_msgs/Joy). 입력이 `input_timeout_sec` (0.15 s) 넘게 없으면 중립 값을 낸다
- 타이머 하나. `publish_interval_file` 이 있으면 기록된 간격대로 다음 틱을 잡는다:
  `vesc_bridge` 가 실차에서 겪는 `/joy` 타이밍을 그대로 겪는다
- 파라미터: `clean_bringup/config/sim_sensors.yaml` 의 `sim_joystick:` 절
- 시험: `test/sim_joystick/`
- CPU: 코어 하나의 2.2 % (2026-12-02, 이 PC). 예산 4 %
