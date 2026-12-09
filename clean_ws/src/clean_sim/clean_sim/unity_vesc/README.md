# unity_vesc

시뮬레이션에서 `vesc_driver_node` 자리에 서는 노드. 계산은 하지 않고 값을 넘겨주기만 한다.
**차가 duty 에 어떻게 반응하는지는 Unity 안에 있다** (`VehicleController.cs` 의 "Real car model", 실측값).

| 파일 | 역할 |
|---|---|
| `node.py` | ROS 배선: 명령 구독, `/sensors/core` 발행, 타이머 |
| `command_map.py` | duty → 스로틀(= duty ÷ 0.09), 서보 → 조향(−1…+1, + 가 좌) (ROS 없음) |

- 입력 토픽: `/commands/motor/duty_cycle`, `/commands/servo/position`
- 출력 토픽: `/sensors/core` (속도 = Unity 전진 속도 × 4614 ERPM, 적용 duty, 전압). Unity 데이터가 1 초 끊기면 발행을 멈춘다
- Unity 쪽 연결: `~/.cache/f1tenth-sim/vesc.sock` (`clean_sim/receiver` 가 접속, 소켓 코드는 `unity_link/server.py`)
- 파라미터: `clean_bringup/config/sim.yaml` 의 `unity_vesc:` 절
- 시험: `test/unity_vesc/`

## Unity 에서 맞춰 둘 것

F1TENTH 의 Vehicle Controller 에서 `Real Car Model` 을 켜고, `Steering Limit` 을 26.2 로 둔다.
`Real Duty Limit` (0.09) 은 이 노드의 `duty_limit` 과 같아야 한다.
