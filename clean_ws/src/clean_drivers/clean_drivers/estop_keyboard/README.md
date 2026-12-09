# estop_keyboard

키보드 E-Stop 노드. `./run_clean.sh <car|sim> estop` 으로 별도 터미널에서 실행한다.

| 파일 | 역할 |
|---|---|
| `node.py` | 키 입력(SPACE = 정지, r = 해제 요청) → `/estop` 발행 |

- 출력: `/estop` (`std_msgs/Bool`, True 는 2 Hz 로 재발행)
