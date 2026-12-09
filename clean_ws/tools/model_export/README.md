# tools/model_export — 학습 결과를 `models/<이름>/` 으로

PC 에서만 쓴다 (PyTorch 와, 결과와 함께 저장된 학습 코드가 필요하다. 차에는 둘 다 필요 없다).

```bash
cd ~/clean_ws
./run_clean.sh sim exec ~/model_test/venv/bin/python tools/model_export/export_model.py <후보 이름>
#   후보 이름: ~/model_test/run.sh list   예) p_core_no_distill, resnet18__flip_color
```

만드는 것: `models/<이름>/spec.yaml`, `policy.onnx`, `guard.onnx`, `check.npz`. 과정은 `export_model.py` 맨 위 설명대로이고,
기록 주행 4개(한 바퀴 1개 + 빨간불 정지가 가장 긴 3개)에서 원본 코드와 drive_core 의 코드가 스텝마다 같은 답을 내야만 폴더를 쓴다
(허용 차이: 조향 0.01°, 속도 0.0002 m/s, 빨간불 확률 0.0002, 빨간불 판정 불일치 0).

## RLPD 액터 (`Model--RLPD/exports/<이름>/`)

```bash
cd ~/clean_ws
./run_clean.sh sim exec ~/model_test/venv/bin/python tools/model_export/export_rlpd.py \
    /sim/DATA/train_sim/Model--RLPD/exports/fulllap_bright_61552_c4_interim --name rlpd_bright_61552_c4
./run_clean.sh sim test && ./run_clean.sh sim bench --model rlpd_bright_61552_c4
tools/drive_replay.sh ~/teach_runs/Data--FullLap_Empty/d000 rlpd_bright_61552_c4 40
```

`Model--RLPD` 가 이미 만든 `policy.onnx` 를 쓰고(해시 확인), `spec.yaml`(`interface: action`)과 `check.npz` 를 만든다. 가드는 `--guard-from`(기본 `p_core_no_distill`)의 것을 복사한다.
기록 주행에서 학습 쪽 코드(`rlpd_core.inference.DrivingController`)와 drive_core 의 코드가 조향 0.0002 rad, 속도 0.0002 m/s 안으로 같아야만 폴더를 쓴다.

## BC-JEPA 정책 (`Model--BC-JEPA/runs/<run>/<백본>/jepa_last.pt`)

```bash
cd ~/clean_ws
./run_clean.sh sim exec ~/model_test/venv/bin/python -B tools/model_export/export_bcjepa.py \
    /sim/DATA/train_sim/Model--BC-JEPA/runs/seq24_flip_color_camera_only_selected_real_aug8/convnext/jepa_last.pt \
    --name cam_convnext_jepa_aug8 --out models/camera/convnext_aug8
tools/model_export/send_models.sh <user>@<jetson> camera/convnext_aug8            # 보낼 목록만
tools/model_export/send_models.sh --send <user>@<jetson> camera/convnext_aug8     # 보낸다 (camera 처럼 묶음 이름을 주면 그 안의 전부)
```

PyTorch 정책을 `interface: action` 의 `policy.onnx` 로 내보내고(영상 정규화와 속도 스케일은 ONNX 안), `spec.yaml` 과 `check.npz` 를 만든다. 가드는 `--guard-from` 의 것을 복사한다.
기록 주행 3개(시뮬 2, 실차 1)에서 학습 쪽 호출과 drive_core 의 코드가 조향 0.0002 rad, 속도 0.0002 m/s 안으로 같아야만 폴더를 쓴다. 시뮬레이터는 띄우지 않는다.
카메라 + LiDAR 모델은 `models/camera_lidar/`, 카메라 모델은 `models/camera/` 에 두고 `model:=camera/convnext_aug8` 처럼 경로로 고른다.
`send_models.sh` 는 이름을 준 모델 폴더만 보드의 `~/clean_ws/models/` 의 같은 자리로 보낸다 (`--send` 가 없으면 목록만).

## 처음 한 번: `onnx` 패키지

PyTorch 의 ONNX 내보내기가 `onnx` 패키지를 요구한다. 지금의 `onnx` 는 numpy 2 를 끌어오는데, `~/model_test/venv` 는 시스템 OpenCV·ROS 때문에
numpy 1.x 여야 한다 (2026-11-30 에 venv 에 그냥 설치했다가 numpy 가 2.2 로 바뀌어 OpenCV 가 깨졌고, 되돌렸다).
그래서 이 도구만 쓰는 폴더에 따로 둔다:

```bash
~/model_test/venv/bin/pip install --no-deps --target ~/clean_ws/tools/model_export/pydeps "onnx==1.18.0" "protobuf==5.29.5"
```

`pydeps/` 는 77 MB 이고 Jetson 으로 보내지 않는다 (README 의 rsync 에 `--exclude pydeps`).
