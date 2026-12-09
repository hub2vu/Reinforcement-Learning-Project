# receiver

Unity 가 접속하는 Socket.IO 서버. Unity 창의 Connect 가 여기에 붙는다. **ROS 노드가 아니다** (ROS 를 쓰지 않는
프로세스 하나).

```text
Unity Socket.cs ⇄ (unity_ack_proxy 4567) ⇄ receiver 4566 ─┬─ lidar.sock    → sim_lidar
                                                           ├─ oak.sock      → sim_oak
                                                           ├─ joystick.sock → sim_joystick
                                                           └─ vesc.sock     ⇄ unity_vesc (속도 ↔ 스로틀·조향)
```

| 파일 | 역할 |
|---|---|
| `app.py` | Socket.IO 서버와 실행 인자. Unity 메시지 하나마다 노드에 넘기고 답을 돌려준다 |
| `relay.py` | 노드 소켓 4개로 나눠 보내기, `unity_vesc` 가 준 최신 명령 보관 (끊기면 다시 접속) |
| `unity_fields.py` | Unity 메시지의 필드 읽기, 답 만들기, 로그용 요약 (소켓 없음) |

- 실행: `tools/sim_up.sh receiver` (`tools/sim_start.sh` 가 부른다). 직접은 `python3 -m clean_sim.receiver --port 4567`
- 필요한 파이썬 패키지: python-socketio 4.6.1, python-engineio 3.14.2, aiohttp. Unity 프로젝트의 Socket.IO
  버전에 맞춘 것이다. `clean_ws/pydeps_receiver/` 에 두고 (`tools/install_pydeps.sh --receiver`)
  이 프로세스에만 경로를 준다. ROS 노드는 이 패키지들을 보지 않는다
- 카메라 영상은 여기서 base64 를 한 번 풀어 JPEG 바이트로 넘긴다. LiDAR 배열은 Unity 가 묶은 그대로 넘기고
  `sim_lidar` 가 푼다. 둘 다 JSON 문자열로 다시 싸지 않는다 (형식: `unity_link/frames.py`)
- 명령이 0.5 초 넘게 새로 오지 않으면 Unity 에 스로틀 0, 조향 0 을 보낸다
- 상태: `curl http://127.0.0.1:4567/health` (`received_frames` 가 늘면 Unity 가 보내는 중)
- 시험: `test/receiver/`
- CPU: 코어 하나의 3.0 % (2026-12-02, 이 PC, Unity 초당 21 메시지). 예산 5 %
