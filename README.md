# RC카 자율주행 강화학습 (RLPD)

1/10 크기 RC카(F1TENTH)가 카메라와 LiDAR만 보고 트랙을 한 바퀴 도는 주행 정책을 강화학습으로 학습하는 코드다.
알고리즘은 RLPD(Reinforcement Learning with Prior Data)다. 미리 모아 둔 시범 주행 기록(오프라인)과 Unity 시뮬레이터에서 정책이 직접 달려 모은 경험(온라인)을 배치마다 절반씩 섞어 recurrent SAC를 학습한다.

이 저장소에는 모델 학습 코드, 실차와 시뮬레이션에서 모델을 돌리는 ROS 2 주행 스택(`clean_ws`), 발표 자료, 주행 영상이 있다.

## 발표 자료와 주행 영상

- [발표 자료 (PDF)](docs/%EB%AF%BC%EA%B2%BD%ED%98%B8_%EA%B0%95%ED%99%94%ED%95%99%EC%8A%B5_%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8.pdf)
- [발표 자료 (PowerPoint)](docs/%EB%AF%BC%EA%B2%BD%ED%98%B8_%EA%B0%95%ED%99%94%ED%95%99%EC%8A%B5_%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8.pptx)
- [실제 주행 영상](videos/real_drive.mp4): 실차 주행 (8초)
- [시뮬레이션 주행 영상](videos/sim_drive.mp4): Unity 시뮬레이터 주행 (19초)

| 실제 주행 | 시뮬레이션 주행 |
|---|---|
| ![실제 주행](videos/real_drive.gif) | ![시뮬레이션 주행](videos/sim_drive.gif) |

## 주행 스택 (clean_ws)

[clean_ws](clean_ws)는 학습한 모델을 차와 시뮬레이터에서 돌리는 ROS 2 Humble 워크스페이스다. Jetson 실차와 WSL + Unity 시뮬레이션이 같은 노드와 토픽을 쓴다. 설치와 실행 방법은 [clean_ws/README.md](clean_ws/README.md)에 있다.

| 경로 | 내용 |
|---|---|
| `clean_ws/src/` | 패키지: `clean_drive` (학습한 모델로 주행), `clean_drivers` (VESC 브리지, 비상정지, 카메라), `clean_sim` (시뮬레이션 전용: Unity 차 연결, 정답 정보, 교사 주행자), `clean_bringup` (launch와 설정), `clean_msgs`, `third_party` |
| `clean_ws/tools/` | 학습데이터 만들기(`teach`), 모델 변환(`model_export`), 시뮬·실차 보정(`sim_calib`), 진단·측정·주행 감시 도구 |
| `clean_ws/docs/` | 구조, Jetson 이식, 시뮬·실차 보정 문서 |
| `clean_ws/models/` | 모델마다 `spec.yaml`. 가중치: [clean_ws_models.zip](https://github.com/hub2vu/Reinforcement-Learning-Project/releases/download/clean_ws-models/clean_ws_models.zip) |
| `clean_ws/wheels/` | Jetson용 wheel 2개 (onnxruntime, depthai) |

## 학습된 모델

| 파일 | 내용 |
|---|---|
| [rlpd_bright_61552_c4_actor.pt](https://github.com/hub2vu/Reinforcement-Learning-Project/releases/download/v1.0/rlpd_bright_61552_c4_actor.pt) | 학습된 Actor (PyTorch, 17 MB, 파라미터 4,291,644개) |
| [rlpd_bright_61552_c4_policy.onnx](https://github.com/hub2vu/Reinforcement-Learning-Project/releases/download/v1.0/rlpd_bright_61552_c4_policy.onnx) | 같은 Actor의 ONNX 변환본 (한 스텝 추론, 17 MB) |

전체 목록: [Releases v1.0](https://github.com/hub2vu/Reinforcement-Learning-Project/releases/tag/v1.0)

실차에 올렸던 가중치다. 온라인 학습을 환경 61,552스텝까지 진행한 실행에서 갈라져 나와, 밝은 바닥 시범으로 Actor를 지도학습(BC)한 뒤 BC 앵커의 오프라인 보정(Phase A)을 350회 한 시점의 Actor다.

PyTorch 파일은 이 저장소의 코드로 불러온다.

```python
import torch
from rlpd_core.models import load_deploy

actor = load_deploy("rlpd_bright_61552_c4_actor.pt", device="cuda")
hidden = None                      # 주행을 시작할 때 비운다
# fpv: uint8 [1, 3, 180, 320] RGB, lidar: float32 [1, 360] (15 m로 자르고 15로 나눈 값),
# speed: [1, 1] m/s, yaw_rate: [1, 1] rad/s (좌회전 양수), prev_action: [1, 2] 직전 정규화 명령
with torch.inference_mode():
    action, hidden = actor(fpv, lidar, speed, yaw_rate, prev_action, hidden=hidden)
steer_rad, speed_mps = actor.action_scale.physical(action[0].cpu().numpy())
```

`action`은 [-1, 1]로 정규화한 (조향, 목표 속도)다. 조향은 ±25°(±0.436 rad), 속도는 0~1.1 m/s로 풀린다.

## 사전학습 모델

영상 인코더의 백본은 timm의 ImageNet 사전학습 가중치에서 시작한다. `timm.create_model(이름, pretrained=True)`가 아래에서 받아 온다 (timm 1.0.22).

| 백본 | timm 이름 | 사전학습 데이터 | 쓰는 곳 | 링크 |
|---|---|---|---|---|
| ConvNeXt-Atto | `convnext_atto` (`d2_in1k`) | ImageNet-1k | RLPD (이 저장소의 학습 코드) | https://huggingface.co/timm/convnext_atto.d2_in1k |
| ResNet18 | `resnet18.a1_in1k` | ImageNet-1k | BC | https://huggingface.co/timm/resnet18.a1_in1k |
| RegNetY-016 | `regnety_016` (`tv2_in1k`) | ImageNet-1k | BC | https://huggingface.co/timm/regnety_016.tv2_in1k |
| ConvNeXt-Nano | `convnext_nano` (`in12k_ft_in1k`) | ImageNet-12k 후 1k 미세조정 | BC | https://huggingface.co/timm/convnext_nano.in12k_ft_in1k |

## 모델 구조

### 학습 및 추론 구조

BC only

![학습 및 추론 구조: BC only](docs/structure_bc_only.png)

BC + RLPD

![학습 및 추론 구조: BC + RLPD](docs/structure_bc_rlpd.png)

### RLPD의 Actor와 Critic

Actor의 입력은 다섯 가지다: 전방 카메라 영상(320×180), LiDAR 360칸, 계측 속도(m/s), 각속도(rad/s, 좌회전 양수), 직전 명령(조향·속도, [-1, 1]).

- **Actor**: `[영상 256, LiDAR 128, Proprio 32]` = 416 → GRU 256 → 정책 head(tanh 가우시안). 영상 인코더는 ConvNeXt-Atto, LiDAR 인코더는 1D CNN이다. Actor 손실은 센서 인코더를 갱신하지 않는다.
- **Critic**: `[영상 256, LiDAR 128, Proprio 32, BEV 128]` = 544 → GRU 256 → Q 5개 앙상블. 위에서 본 BEV 영상의 임베딩은 Critic만 본다(비대칭 Actor-Critic). Target은 EMA(τ 0.005) 사본이다.
- **Proprio 인코더**: 속도·각속도·직전 명령 4차원 → `Linear(4, 32) → LayerNorm → SiLU`. Actor와 Critic이 따로 가진다.
- 판단 주기는 10 Hz다. GRU 한 스텝이 0.1초다.
- 차에 올리는 것은 Actor(센서 인코더, Proprio 인코더, GRU, 정책 head)뿐이다.

| 학습 설정 (`config/rlpd_rtx4060.yaml`) | 값 |
|---|---|
| 배치 | 시퀀스 32개 = 오프라인 16 + 온라인 16 |
| 시퀀스 길이 | 8스텝 (앞 4스텝은 GRU 워밍업) |
| 갱신 | 환경 1스텝마다 Critic 2회, Actor·온도 1회 |
| Critic 수 / 부분 선택 | 5 / 2 |
| 할인율 γ / target τ | 0.99 / 0.005 |
| 학습률 | 백본 3e-5, Critic·Actor·온도 3e-4 |
| 온라인 버퍼 | 80,000행 (디스크 memmap, 약 14 GB) |
| 학습 시작 | 온라인 전이 2,000개가 모인 뒤 |

### 보상

행동의 결과로 도달한 자세에서 계산한다(`rlpd_core/rewards.py`).

```
reward = progress × v_progress − lateral × d_lat² − heading × |heading_error|
         − steering_change × |Δ조향| + alive − crash × (충돌·이탈)
```

| 단계 | 바뀌는 것 | 설정 파일 |
|---|---|---|
| 1단계 | progress 1.0, alive +0.1, lateral 1.0, heading 0.25, steering_change 0.05, crash 15 | 기본값 |
| 2단계 (속도) | progress 2.5, alive −0.1. 0.08 m/s 미만이 25스텝 이어지면 −5 하고 종료 | `config/rlpd_stage2_speed.yaml` |
| 3단계 (구간별 목표 속도) | 목표가 있는 구간의 진행 항이 `progress × (목표 − \|v − 목표\|)` | `config/rlpd_stage3_zone_speed.yaml` |
| 4단계 (지그재그 경로) | 엇갈린 콘 구간에서 lateral 25, heading 1.0. 느린 주행·정지에 추가 벌점 | `config/rlpd_stage4_zigzag_path.yaml` |

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `train_rlpd.py` | 학습 진입점: Unity에서 경험 수집, 버퍼 저장, 갱신, 저장과 이어하기 |
| `rlpd_core/learner.py` | RLPD 학습기 (Critic·Actor·온도 갱신, BC 앵커 항) |
| `rlpd_core/models.py`, `encoders.py`, `bev.py` | Actor, Critic 앙상블, 센서 인코더, 고정 BEV 인코더 |
| `rlpd_core/replay.py` | 리플레이 버퍼와 오프라인·온라인 혼합 배치 |
| `rlpd_core/rewards.py`, `zones.py`, `stage2.py` | 보상, 구간별 규칙, 보상 단계 전환 |
| `rlpd_core/unity_env.py` | Unity 시뮬레이터와의 동기식 10 Hz 인터페이스 |
| `rlpd_core/spawn.py`, `focus.py`, `look.py`, `mirror.py`, `cones.py`, `anchor.py` | 학습 옵션: 시작 위치, 데모 포커스, 바닥 밝기, 좌우 반전, 콘 뒤집기, BC 앵커 |
| `config/` | 학습 설정, 단계 파일, 옵션 파일 |
| `config/tracks/` | 보상 계산용 중심선(`x,y` CSV), 구간표(`.zones.csv`), 콘 위치(`.map.json`) |
| `scripts/build_offline_buffer.py` | 시범 주행 기록을 오프라인 버퍼로 변환 |
| `scripts/add_offline_drives.py`, `add_mirror_embeddings.py` | 오프라인 버퍼에 시범 추가, 좌우 반전용 BEV 임베딩 생성 |
| `scripts/stage2_transition.py`, `zone_speed_transition.py`, `zone_rules_transition.py` | 보상 단계를 바꿀 때 두 버퍼의 보상 열을 다시 계산 |
| `scripts/fit_map_expert_bc.py`, `prepare_expert_phase_b.py` | 전문가 시범으로 LiDAR 인코더와 Actor를 지도학습, 그 가중치로 온라인 실행 준비 |
| `unity/RlpdBridge.cs` | Unity 쪽 브리지 (시뮬레이터 프로젝트의 `Assets/Scripts`에 넣는다) |
| `docs/` | 발표 자료 (PowerPoint, PDF), 학습 및 추론 구조 그림 |
| `clean_ws/` | 실차·시뮬레이션 ROS 2 주행 스택 |
| `videos/` | 실제 주행과 시뮬레이션 주행 영상 (mp4, 미리보기 gif) |

## 준비물

| 항목 | 내용 |
|---|---|
| Python | 3.10 이상. CUDA용 PyTorch·torchvision. 확인한 환경: RTX 4060 Laptop, PyTorch 2.10.0+cu128, timm 1.0.22 |
| 시뮬레이터 | Unity 6 AutoDRIVE의 F1TENTH 씬에 `unity/RlpdBridge.cs`를 붙인 학습용 씬. Unity 프로젝트는 이 저장소에 없다 |
| 시범 주행 기록 | `Data--<시나리오>/d*/` 폴더들 (`samples.npz`, `meta.json`, `frames.zip`, `bev.zip`). 이 저장소에 없다 |
| BEV 인코더 | BC 모델을 학습할 때 만든 `bev_encoder.pth`. Critic의 BEV 임베딩을 만드는 고정 인코더다. 이 저장소에 없다 |
| 디스크 | 오프라인 버퍼 약 9 GB, 온라인 버퍼 약 14 GB |

설정 파일 일부(`config/demo_focus_*.yaml`, `looks_bright_floor.yaml`, `mirror_map_and_cones.yaml`)에는 Unity 프로젝트의 `real_car.json` 경로가 `D:/SIMULATION/AutoDRIVE/...`로 적혀 있다. 자기 프로젝트 경로로 바꾼다.

## 실행 방법

### 1. 설치

```powershell
git clone https://github.com/hub2vu/Reinforcement-Learning-Project.git
cd Reinforcement-Learning-Project
python -m pip install -r requirements.txt
```

PyTorch는 자기 GPU에 맞는 CUDA 빌드를 먼저 설치한다.

### 2. 오프라인 버퍼 만들기

시범 주행 기록을 리플레이 형식으로 바꾼다. `--data-root`는 `Data--*` 폴더들이 있는 곳이다(기본값은 이 저장소의 상위 폴더).

```powershell
$bev = "<경로>\bev_encoder.pth"
python scripts/build_offline_buffer.py --data-root <Data 폴더들이 있는 곳> --bev-checkpoint $bev --output buffers/prior_yawrate --device cuda
```

- `--source Data--FullLap_Empty`처럼 시나리오를 고를 수 있다(여러 번 줄 수 있다). `--split train|val|all`로 분할을 바꾼다. 기본은 에피소드 번호 기준 앞 80 %다.
- 행동은 실제 전송된 조향과 목표 속도, 속도 입력은 계측 속도다. 빨간불 정지 구간은 뺀다. 충돌 전이의 보상은 포함하고 그 뒤 스텝은 가린다.
- 중심선은 `config/tracks/<시나리오>.csv`를 쓴다. 다른 트랙은 `--centerline`으로 준다.

### 3. Unity 연결

1. `unity/RlpdBridge.cs`를 Unity 프로젝트의 `Assets/Scripts`에 복사한다.
2. 학습할 트랙의 씬에 빈 GameObject를 만들고 `RlpdBridge`를 붙인 뒤, 시나리오 이름을 중심선 CSV의 이름과 같게 적는다.
3. 씬을 Play 상태로 둔다. 브리지는 `127.0.0.1:9876`에서 학습기를 기다린다.

브리지는 행동 하나를 받으면 물리를 0.1초 진행하고 멈춘 뒤 관측(영상, LiDAR, 속도, 각속도, 위치)을 돌려준다. 학습기가 갱신하는 동안 시뮬레이션 시간은 흐르지 않는다.

### 4. 학습

```powershell
python train_rlpd.py --offline buffers/prior_yawrate --bev-checkpoint $bev --scenario Data--FullLap_Empty --run-dir runs/full_lap_01 --steps 10000
```

씬의 콘 배치가 시범을 기록할 때와 다르면 그 씬의 중심선을 `--centerline`으로 준다.

```powershell
python train_rlpd.py --offline buffers/prior_yawrate --bev-checkpoint $bev --scenario Scene--FullLap_TrafficSignal_20261201 --centerline config/tracks/Scene--FullLap_TrafficSignal_20261201.csv --run-dir runs/fulllap_01 --steps 10000 --save-every 500
```

실행 폴더에 남는 것:

| 파일 | 내용 |
|---|---|
| `training.pt` | 학습기 전체와 옵티마이저 (이어하기용) |
| `deploy_actor.pt` | Actor만 (`load_deploy`로 불러온다) |
| `online/` | 온라인 리플레이 버퍼 |
| `progress.json`, `settings.json` | 스텝·에피소드 번호, 실행 설정 |

첫 실행 때 timm이 ConvNeXt-Atto의 ImageNet 사전학습 가중치를 내려받는다.

### 5. 멈추고 이어하기

같은 명령에 `--resume`을 붙이면 마지막 저장 지점부터 `--steps`까지 계속한다. `--steps`는 처음부터 센 전체 스텝 수다.

```powershell
python train_rlpd.py --offline buffers/prior_yawrate --bev-checkpoint $bev --scenario Data--FullLap_Empty --run-dir runs/full_lap_01 --steps 30000 --resume
```

- 저장은 `--save-every` 스텝마다 한다(기본 5,000).
- 실행 폴더에 `STOP`이라는 빈 파일을 만들면 그 스텝까지 저장하고 끝난다. Ctrl+C로 끝내도 마지막으로 끝낸 스텝까지 저장한다.
- 이어할 때는 설정 파일, 오프라인 버퍼, `--scenario`, `--offtrack-m`, `--episode-steps`가 처음과 같아야 한다.

### 6. 보상 단계 바꾸기

실행의 가중치와 두 버퍼를 그대로 두고 보상만 바꿔 이어한다. 전환 스크립트가 두 버퍼의 보상 열을 새 보상으로 다시 계산하고, 원래 값은 실행 폴더에 백업한다. `--dry-run`을 붙이면 쓰지 않고 숫자만 보여준다.

```powershell
# 2단계 (속도)
python scripts/stage2_transition.py --run-dir runs/<run> --offline buffers/prior_yawrate
python train_rlpd.py <같은 인자> --resume --stage2 config/rlpd_stage2_speed.yaml

# 3단계 (구간별 목표 속도)
python scripts/zone_speed_transition.py --run-dir runs/<run> --offline buffers/<버퍼> --stage config/rlpd_stage3_zone_speed.yaml --centerline config/tracks/<중심선>.csv
python train_rlpd.py <같은 인자> --resume --stage2 config/rlpd_stage3_zone_speed.yaml

# 4단계 (지그재그 구간의 경로 계수)
python scripts/zone_rules_transition.py --run-dir runs/<run> --offline buffers/<버퍼> --stage config/rlpd_stage4_zigzag_path.yaml --centerline config/tracks/<중심선>.csv
python train_rlpd.py <같은 인자> --resume --stage2 config/rlpd_stage4_zigzag_path.yaml
```

단계를 바꾼 뒤 처음 한 번은 Critic만 1,000회 갱신하고(시뮬레이터 스텝 없음) 주행을 시작한다.

### 7. 학습 옵션

이어하는 명령에 붙인다. 빼고 이어하면 원래대로 돌아간다.

| 옵션 | 하는 일 | 설정 파일 예 |
|---|---|---|
| `--spawns` | 학습 주행의 일부를 트랙의 정한 지점에서 시작 | `config/spawn_zigzag.yaml` |
| `--demo-focus` | 추가한 시범에서 오프라인 표본을 더 뽑고, 그 행에서 Actor가 시범 행동을 따르는 항을 더함 (`--spawns`와 함께) | `config/demo_focus_zigzag.yaml` |
| `--looks` | 학습 주행의 일부를 밝은 바닥으로 | `config/looks_bright_floor.yaml` |
| `--mirror` | 주행의 일부를 좌우 반전(관측·조향)하거나 지그재그 콘을 반대편으로 | `config/mirror_map_and_cones.yaml` |
| `--bc-anchor` | Actor를 오프라인 행동에 묶는 모방 항. Phase A(오프라인 보정) 뒤 Phase B(온라인, Q 필터) | `config/rlpd_stage2_bc_anchor.yaml` |
| `--offline-changed` | 오프라인 버퍼를 바꿔 이어할 때 처음 한 번 | — |
| `--tensorboard` | BC 앵커 지표를 TensorBoard에도 기록 | — |

오프라인 버퍼에 시범을 더할 때:

```powershell
python scripts/add_offline_drives.py --base buffers/prior_yawrate --output buffers/prior_yawrate_zigzag --source Data--ConeZigzag_WideEntry --centerline config/tracks/Scene--FullLap_TrafficSignal_20261202_ConeEx.csv --bev-checkpoint $bev --device cuda
python train_rlpd.py <같은 인자> --resume --offline buffers/prior_yawrate_zigzag --offline-changed
```

`--mirror`를 쓰려면 버퍼에 좌우 반전된 BEV 임베딩을 먼저 만든다.

```powershell
python scripts/add_mirror_embeddings.py --buffer buffers/<버퍼> --bev-checkpoint $bev --device cuda
```

BC 앵커를 켠 예:

```powershell
python train_rlpd.py --resume --run-dir runs/<run> --offline buffers/<버퍼> --bev-checkpoint $bev `
  --scenario Scene--FullLap_TrafficSignal_20261201 --centerline config/tracks/Scene--FullLap_TrafficSignal_20261203_ConeEx.csv `
  --stage2 config/rlpd_stage4_zigzag_path.yaml --bc-anchor config/rlpd_stage2_bc_anchor.yaml `
  --spawns config/spawn_zigzag_anchor.yaml --mirror config/mirror_map_and_cones.yaml --save-every 500
```

전체 옵션은 `python train_rlpd.py --help`에 있다.
