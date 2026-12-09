# camera

카메라 프레임 소스와 카메라 단독 시험 노드.

| 파일 | 역할 |
|---|---|
| `frame_source.py` | `DepthAISource`(실차, OAK 직접) / `RosCompressedSource`(sim, JPEG). 4단계 `drive_core` 도 이 파일을 쓴다 |
| `node.py` | `camera_node`: 단독 시험용. 주행 중에는 띄우지 않는다 |

- 입력(sim): `/oak/rgb/image_raw/compressed`
- 출력: `/clean/debug/camera/compressed`
- 파라미터: `car.yaml`, `sim.yaml` 의 `camera_node:` 절
- 시험: `test/camera/`
