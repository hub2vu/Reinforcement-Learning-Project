# sim_bev

시뮬레이터가 위에서 내려다본 영상(BEV)을 토픽 하나로 내는 노드. **시뮬레이션 전용**이고 `/sim/truth` 와 같은 정답 정보다:
차 위에 떠서 바닥을 똑바로 내려다보는 카메라는 실차에 없다. 학습데이터에 "배울 것" 또는 "확인용" 으로 같이 녹화된다.
실차를 몰 노드는 이것을 구독하면 안 된다.

| 파일 | 역할 |
|---|---|
| `node.py` | ROS 배선: 받은 영상 중 가장 새 것을 `/sim/bev/compressed` 로 발행 |
| `bev_link.py` | Unity 가 보내는 바이트 열에서 JPG 한 장씩 꺼낸다 (ROS 없음) |

- 입력: Unity 의 `Assets/Scripts/RealCar/SimBevCamera.cs` 가 `127.0.0.1:4569` 로 보낸다 (`real_car.json` 의 `bev_port`, 0 = 끔).
  영상 한 장 = 길이 4 바이트(big-endian) + JPG. 초당 `camera_fps` 장 (전방 카메라와 같은 방식으로 만든다)
- 어느 카메라인가: 렌더 텍스처 이름이 `real_car.json` 의 `bev_texture` 인 카메라. F1TENTH 씬에서는 차의 `Rearcam` 이다 —
  **이름만 후방 카메라**이고, 차 위 1.18 m 에서 아래를 보는 직교 카메라다 (텍스처 `Vehicle 1 Rear Camera`, 720×720)
- 출력 토픽: `/sim/bev/compressed` (`sensor_msgs/CompressedImage`, JPG 그대로). 한 장이 수십 kB 라서 reliable QoS
- 영상이 바닥의 몇 m 를 담는지, 차의 어느 쪽이 위인지는 Unity 가 카메라를 찾을 때 `Logs/sim_bev.json` 에 쓴다
  (`make_samples.py` 가 `meta.json` 의 `bev` 로 옮긴다). 씬에서 카메라를 바꾸면 이 파일도 따라 바뀐다
- 파라미터: `clean_bringup/config/sim.yaml` 의 `sim_bev:` 절 (`port`)
- 시험: `test/sim_bev/`
- 포트를 열고 Unity 를 기다리는 부분은 `sim_truth` 와 같은 코드다: `clean_sim/unity_port.py`
