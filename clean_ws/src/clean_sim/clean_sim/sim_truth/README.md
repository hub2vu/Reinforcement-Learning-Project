# sim_truth

시뮬레이터만 아는 정답 정보를 토픽 하나로 내는 노드. **시뮬레이션 전용**이다. 실차에는 이 토픽이 없으므로
실차를 몰 노드는 이것을 구독하면 안 된다. 쓰는 곳은 학습데이터를 만드는 주행자와, 주행을 검사하는 도구뿐이다.

| 파일 | 역할 |
|---|---|
| `node.py` | ROS 배선: 받은 값 중 가장 새 것을 `/sim/truth` 로 발행 |
| `truth_link.py` | Unity 가 보내는 글 줄을 숫자로 바꾼다. 좌표 변환도 여기 (ROS 없음) |

포트를 열고 Unity 를 기다리는 부분은 `sim_bev` 와 같이 쓰는 `clean_sim/unity_port.py` 에 있다.

- 입력: Unity 의 `Assets/Scripts/RealCar/SimGroundTruth.cs` 가 `127.0.0.1:4568` 로 초당 50 줄 (`real_car.json` 의 `truth_port`)
- 출력 토픽: `/sim/truth` (`clean_msgs/SimTruth`) — 뒷축 가운데의 위치·방향, 속도, 요레이트, 적용된 조향각,
  충돌 횟수, 신호등이 빨간불인지, 켜져 있는 다른 차들의 위치
- 좌표 `sim_map`: X = Unity x, Y = Unity z [m], 위에서 본 평면, 각도는 +X 에서 반시계
- 파라미터: `clean_bringup/config/sim.yaml` 의 `sim_truth:` 절 (`port`), `map_file` (기본 `/sim/AutoDRIVE/Logs/sim_map.json`)
- 시험: `test/sim_truth/`

**달릴 길이 없는 "다른 차" 는 뺀다** (`truth_link.no_vehicles`, 2026-11-29). Unity 는 `WaypointFollower` 가 붙은 물체를 모두 다른 차로 보낸다.
사용자가 콘 통로를 놓은 `Obstacle1 (1)/GameObject` 에도 그것이 붙어 있어서 (길 0 개, 보이지 않는 빈 물체), 통로 주행의 모든 샘플에 "다른 차가 보임" 이 찍혔다.
노드는 시작할 때 지도의 `cars` 에서 길(`waypoints`)이 없는 것의 자리를 읽고, 그 자리에서 5 cm 안에 있는 차를 `/sim/truth` 에 넣지 않는다.
몇 개를 뺐는지는 시작할 때 로그에 나온다. 장면에서 그 물체의 `WaypointFollower` 를 떼면 이 거름은 할 일이 없어진다.

트랙 조각·콘·터널 벽·감지 구역의 위치는 움직이지 않으므로 토픽이 아니라 파일로 나온다:
Unity 의 `Logs/sim_map.json` (Play 3 초 뒤에 쓴다).
