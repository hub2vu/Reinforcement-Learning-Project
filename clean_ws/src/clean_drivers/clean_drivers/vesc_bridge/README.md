# vesc_bridge

`/ackermann_cmd` 를 VESC duty / 서보 명령으로 바꾸는 노드. 안전 게이트가 여기 하나에만 있다.

| 파일 | 역할 |
|---|---|
| `node.py` | ROS 배선만: 구독·발행·50 Hz 타이머. 판단 로직 없음 |
| `safety.py` | 정지 판정 `ESTOP > DEADMAN > CMD_TIMEOUT > RUNNING` (ROS 없음) |
| `vesc_math.py` | 속도→duty (팀 1112 피드포워드+PI), 조향→서보 (ROS 없음) |

- 입력: `/ackermann_cmd`, `/joy`, `/sensors/core`, `/estop`
- 출력: `/commands/motor/duty_cycle`, `/commands/servo/position` (`arm:=true` 일 때만), `/clean/vesc/state`
- 파라미터: `clean_bringup/config/car.yaml`, `sim.yaml` 의 `vesc_bridge:` 절
- 시험: `test/vesc_bridge/` (단위), `tools/bridge_selftest.py` (노드 종단)
