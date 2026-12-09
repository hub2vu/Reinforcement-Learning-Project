# lane_unet (보존)

노드가 아니다. **실험 기록으로 보존하는 코드**이고, 지금 주행에는 쓰지 않는다.

Behavior Cloning 으로만 학습한 모델을 보드에 올려 보던 때, 실차 OAK 가 장치 안에서 돌리던 차선 U-Net 을
시뮬레이션에서 똑같이 돌리려고 만든 것이다. 기존 `f1tenth_sim_sensors` 패키지에 있던 것을 그대로 옮겼다
(2026-12-02). 원본은 `~/project/F1tenth/f1tenth_ws/src/f1tenth_sim_sensors` 에 그대로 있다.

| 파일 | 역할 |
|---|---|
| `lane_unet.py` | PyTorch 체크포인트를 ONNX 로 쓰는 변환기, OpenCV DNN 으로 돌리는 `LaneUNet`, numpy 기준 구현 |
| `lane_unet.onnx` | 변환해 둔 모델 (입력 224×128, 차선일수록 출력이 낮다) |

- 지금 `sim_oak` 는 이 코드를 부르지 않는다. 다시 쓰려면 영상을 풀어 `LaneUNet(...).mask(bgr)` 를 부르는
  노드를 따로 만든다 (`sim_oak` 에 섞지 않는다)
- 시험: `test/lane_unet/` (변환기가 기준 구현과 같은 값을 내는지, 흰 테이프를 차선으로 표시하는지)
