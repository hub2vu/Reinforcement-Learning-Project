# tools/sim_calib — Unity 차를 실차 기록에 맞추기

실차에서 기록한 duty(와 서보)를 Unity 차에 그대로 넣고, Unity 의 반응을 실차와 나란히 비교한다.
주행 모델은 필요 없다. 데드맨도 쓰지 않는다 (`unity_vesc` 에 명령을 직접 보낸다).

| 파일 | 무엇을 재나 |
|---|---|
| `replay.py` | 기록의 한 구간(정지 → 주행 → 정지)을 재생. 속도 오차, Unity 가 실차보다 몇 ms 늦는지, 주행 거리. `--steering` 이면 요레이트도 |
| `steer_sweep.py` | 일정 속도에서 서보를 단계별로 바꿔 Unity 의 조향각을 실차 값과 비교 |
| `latency.py` | 명령을 바꾼 뒤 Unity 의 반응이 토픽에 보이기까지 걸리는 시간 (가속, 감속, 조향) |
| `lidar_check.py` | `/scan` 의 샘플 수, 각도, 주기, 지연, 가려진 방향을 실차 값과 나란히 |
| `body_roll.py` | 코너에서 카메라가 얼마나 기우는지 (영상의 지평선 기울기, 1 m/s² 당 도). 빈 평면에서만 쓴다 |
| `../sim_replay.sh` | `replay.py` 의 짧은 실행 명령 |

## 순서

1. Unity: Play, Connect. F1TENTH 의 `Real Car Model` 이 켜져 있어야 한다. 차 주변이 비어 있어야 한다.
2. `~/clean_ws/tools/sim_start.sh arm:=false` (vesc_bridge 가 명령을 내지 않게. `arm:=true` 면 도구가 거부한다)
3. 아래 중 하나:

```
~/clean_ws/tools/sim_replay.sh                 # 구간 목록
~/clean_ws/tools/sim_replay.sh 3 --steering    # 3 번 구간을 조향까지 재생 (넓은 공간 필요)
~/clean_ws/tools/sim_replay.sh 1               # 1 번 구간, 조향은 직진 고정
cd ~/clean_ws && ./run_clean.sh sim exec python3 tools/sim_calib/steer_sweep.py
cd ~/clean_ws && ./run_clean.sh sim exec python3 tools/sim_calib/latency.py
```

결과는 화면과 `log/sim_calib/` (`.csv`, `.png`) 에 남는다.

## 값을 고치는 곳

Unity 프로젝트의 `Assets/StreamingAssets/real_car.json`. Play 중에 저장하면 1 초 안에 적용된다 (재컴파일 없음).
이 파일이 있으면 Inspector 의 `Real ...` 값과 `Steering Limit` 보다 파일이 우선한다.
각 값의 뜻과 실측 근거는 `docs/SIM_REAL_CALIBRATION.md`.

Unity 가 지금 어떤 상태인지(프레임 수, 물리 스텝, 카메라 캡처 시간)는 Unity 프로젝트의
`Logs/real_car_diag.csv` (1 초에 한 줄) 와 `Logs/real_car_info.txt` 에 적힌다.

## 실차 속도 기록의 한계

VESC 속도는 바퀴(모터) 속도다. 한 샘플씩 0 이 섞이고, duty 0 에서 0.25 m/s 아래는 값을 잃는다.
`replay.py` 는 그런 표본을 오차 계산에서 뺀다 (csv 의 `real_ok` = 0, 그림의 회색 점선).
전진 ↔ 후진을 급하게 바꾸는 구간은 바퀴가 미끄러져 바퀴 속도와 차 속도가 달라지므로 비교에 맞지 않는다.
