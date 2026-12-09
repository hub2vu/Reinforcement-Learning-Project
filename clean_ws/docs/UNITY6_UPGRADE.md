# Unity 6.6 으로 올리기 (2026-12-01)

왜: Unity 공식 CLI(`unity`)로 에디터를 직접 조작하려면 프로젝트에 `com.unity.pipeline` 패키지가 있어야 하고, 그 패키지는 Unity 6.0 이상만 지원한다
(2022.3 에 `unity pipeline install` 을 하면 "Pipeline 패키지에는 Unity 6.0 이상이 필요합니다" 로 거부한다). 그동안은 "Unity 클릭 → Stop → Play → Connect → autonomous" 를
사람이 눌러야 했다.

## 지금 상태 (2026-12-01 저녁부터)

올린 프로젝트가 주 프로젝트다. 2022.3 원본은 사용자 결정으로 지웠다 (12/01 18:30).

| | |
|---|---|
| 폴더 | `D:\SIMULATION\AutoDRIVE` (WSL `/sim/AutoDRIVE`). 올리는 동안에는 사본 `AutoDRIVE_U6` 였고, 검증 뒤 원본 자리의 이름으로 바꿨다 |
| Unity | **6000.6.11f1**, HDRP 17.6.0, `com.unity.pipeline` 1.0.1 (2022.3.62f3, HDRP 14.0.12 에서 올림) |
| 2022.3 원본에서 옮겨 온 것 | `.git` (8.3 GB. `main` 에 푸시하지 않은 커밋 1 개가 있다), `Recordings\` (11/15 영상 18 개), `Logs\unity2022.3_last\` (2022.3 이 마지막으로 쓴 `sim_map.json`, `real_car_*.txt`, `real_car_diag.csv`, `sim_bev.json`) |
| 없어진 것 | 업그레이드가 고쳐 쓴 파일 276 개의 2022.3 판 (장면 포함), 2022.3 의 `Library` |

올린 프로젝트는 2022.3 에서 다시 열 수 없다. 2022.3 상태로 남은 것은 git 의 9/2 커밋뿐이고, 그 뒤의 작업은 커밋된 적이 없다.
`git status` 는 이제 업그레이드 전체를 9/2 커밋에 대한 변경으로 보여 준다 (`Ready Player Me` 는 삭제로, `_removed_for_unity6/` 는 새 폴더로).

이름이 원본과 같으므로 WSL 쪽 도구는 설정 없이 이 프로젝트를 읽는다 (기본값 `/sim/AutoDRIVE`). 다른 프로젝트로 시험할 때만 환경 변수를 준다 (`run_clean.sh` 가 넘겨 준다):

    export CLEAN_UNITY_PROJECT=/sim/<다른 프로젝트>     # real_car.json 과 Logs/sim_map.json 을 이 프로젝트에서 읽는다

읽는 곳: `tools/teach/unity_setting.py` (`PATH`, `MAP`), `check_drive.py`·`make_samples.py` 의 `--map` 기본값, `teach.launch.py` (주행자와 `sim_truth` 의 `map_file`), `tools/drive_sim_test.sh`.

이름을 바꾼 뒤 확인한 것: 에디터가 열리고 컴파일 오류 0, 장면 객체 1,730 개·빠진 스크립트 0·타일 35 개, 변수 없이 주행자 두 바퀴 (64 – 65 s, 충돌 0, 멈춤 0, Play 중 오류 0).
첫 바퀴는 지그재그에서 차체 모서리가 차선 중앙에서 35.2 cm (기준 35.0) 로 검사에서 떨어졌고 둘째는 34.4 cm 로 통과했다 (아래 "남은 일").

SSD 는 exFAT 이고 할당 단위가 1 MB 라 파일 하나가 최소 1 MB 를 차지한다. 이 프로젝트는 디스크에서 `Assets` 9.8 → 21.6 GB, `Library` 7.6 → 69.8 GB 이다.
프로젝트를 통째로 복사하면 약 90 GB 가 들고, 2022.3 원본을 지우자 142 GB 가 비었다.

## 올리면서 바꾼 것

| 무엇 | 왜 |
|---|---|
| `Assets/Plugins/Ready Player Me` 를 `_removed_for_unity6/Plugins/` 로 옮김 (지우지 않음) | 에디터 UI 코드가 6.6 에서 없어진 `UxmlFactory`/`UxmlTraits` 를 쓴다 (오류 12 개). 이 플러그인을 참조하는 코드는 폴더 밖에 없다 |
| `GetInstanceID()` 16 군데 (5 개 파일) | 6.6 에서 오류가 됨 ("Use GetEntityId instead"). `RealCarCamera.cs`, `FrameGrabber.cs`, `LIDAR.cs` 는 숫자 ID 대신 카메라·콜라이더 객체를 사전의 키로 쓴다 (2022.3 에서도 그대로 컴파일되는 형태). `LapTimer.cs` 와 RGL 플러그인의 `SceneManager.cs` 는 `GetHashCode()` |
| `Assets/Editor/NeoRacerBuilder.cs` 한 줄 | `objectReferenceInstanceIDValue` → `objectReferenceEntityIdValue` |
| `Packages/manifest.json` | 에디터가 자동으로 올림 (HDRP 17.6, uGUI 2.6 = TextMeshPro 포함, Cinemachine 6.6, ML-Agents 4.2, XR Interaction Toolkit 3.6 등). `com.unity.pipeline` 1.0.1 추가 |
| Vehicle Physics Pro 의 DLL 1 개 | 에디터의 API Updater 가 고침 (`PhysicMaterial` → `PhysicsMaterial`, `Rigidbody.velocity` → `linearVelocity`) |
| 장면 `F1TENTH_Simulation ver2.unity` | 6.6 형식으로 다시 저장 |

이날 2022.3 에서 한 스크립트 수정(바닥색 `road_color`·고정 노출, `Line` 묶음 안의 타일 찾기, `steer_deg` 단위)은 올리기 전에 들어가 있어서 그대로 있다.
그 밖의 스크립트 590 개 중 위 다섯 파일 말고는 고친 것이 없다. `Rigidbody.velocity` 같은 이름 바뀐 API 는 경고만 낸다.

가져오기 오류 4 건 (`Hunter SE`, `OpenCAV`, `Husky`, `Go-Kart` 프리팹이 없는 센서 프리팹을 참조) 은 2022.3 에서도 없던 에셋이라 업그레이드와 무관하다.

## 확인한 것 (2022.3 원본과 올린 사본을 나란히 두고. 같은 장면, 같은 `real_car.json`)

| 확인 | Unity 2022.3 | Unity 6000.6 |
|---|---|---|
| 장면 | — | 객체 1,730 개, 빠진 스크립트 0, 재질 없음 0, 오류 셰이더 0, `Map2_moving object/Line` 타일 35 개 |
| 카메라 자세 (`Logs/real_car_camera.txt`: 렌즈 위치·각도, 바닥 점 15 개의 화소) | 기준 | 소수점 둘째 자리까지 같음 |
| 출발 자리의 화면 (도로 / 차선 / 옆 바닥 / 지평선 위 / 전체 평균) | 13 / 215 / 4 / 6 / 24 | 13 / 214 / 5 / 6 / 24 |
| 지도 (`sim_map.json`) | 콜라이더 230, 콘 85 | 타일 35, 콜라이더 230, 콘 85 |
| 주행자 한 바퀴 (`teach_drive.sh 66`) | 64 – 67 s | 64 s, 1.02 바퀴, 충돌 0, 검사 통과 |
| 콘 받침까지 (지그재그 / 통로) | 4.0 – 5.1 / 5.4 – 7.3 cm | 4.8 / 7.0 cm |
| 빨간불 정지 (범퍼 – 정지선) | 6.5 – 14.3 cm | 9.6, 9.9 cm |
| 속도 반응 (명령 → 실제 속도의 늦음 / 출발 0.1 → 0.7 m/s / 빨간불 제동 0.6 → 0.05 m/s) | 0.5 – 0.6 s / 0.7 – 0.8 s / 1.3 – 1.9 s, 0.38 – 0.41 m | 0.6 s / 0.7 – 0.8 s / 1.2 – 1.4 s, 0.37 – 0.43 m |
| 측정 속도 ÷ 실제 속도 | 1.000 | 1.000 |
| 조향 지연 (서보 명령 → 바퀴각) | 60 – 75 ms (`steering_delay_s` 0.05) | 80 ms (0.06 으로 올린 값. 실차 75 – 80 ms) |
| 같은 자세에서 잰 스캔의 차이 (거리 중앙값) | 두 바퀴끼리 1.9 cm | 2022.3 과 1.4 – 1.9 cm |
| 판단 시점의 입력 나이 (영상 / 스캔 중앙값) | 19 – 21 / 19 – 21 ms | 22 / 18 ms |
| Unity 프레임 수 (주행 중) | 20 – 30 fps | 29 fps (24 – 35) |

첫 바퀴는 Unity 가 1.04 s 멈춰서 검사에서 떨어졌다 (HDRP 17 로 바뀐 뒤 첫 주행이라 셰이더를 처음 컴파일한다). 두 번째 바퀴부터는 0.18 s 이하.

### 풀리지 않은 차이 하나: 모델의 폐루프 주행

`p_core_no_distill` (2022.3 영상으로 학습) 을 6.6 에서 `drive_sim_test.sh` 로 세 번 달렸다.

| | 2022.3 (11/30 저녁, 두 번) | 6000.6 (12/01, 장면 그대로 다섯 번) |
|---|---|---|
| 한 바퀴 | 61.2, 61.7 s | 57.8 – 58.7 s |
| 충돌 / 콘·터널 접촉 / 차선 이탈 | 0 / 0 / 0 | 0 / 0 / 0 |
| 빨간불에서 바퀴가 정지선에 걸림 | 0 / 2 | 매번 2 / 2 |
| 지그재그 콘까지 | 3.7, 3.8 cm | 1.2 – 1.7 cm |
| 콘 통로 / 터널 벽까지 | 6.7 – 8.2 / 11.3 – 11.7 cm | 6.9 – 7.8 / 7.8 – 13.2 cm |

조향값 탓은 아니다 (200 °/s·0.05 로 되돌려도 57.8 s, 2/2, 1.3 cm). 화면 설정이 남은 탓도 아니다: 오후의 세 번은 바닥색 시험을 한 Play 세션에서 달렸는데,
저녁에 화면 설정을 한 번도 건드리지 않은 새 Play 세션에서 두 번 더 달려도 같았다 (58.2, 58.7 s, 2/2, 1.2 – 1.7 cm). 2022.3 쪽 기록은 11/30 장면에서 달린 것이고 그 뒤 장면이 바뀌었다
(12/01 새벽에 상자들이 트랙 가까이 옮겨졌고, 낮에 터널 재질 등이 바뀌었다). 위 표의 직접 비교(화면, 스캔, 차량 반응)는 모두 같으므로 장면 변경 쪽일 가능성이 크지만,
장면에서 달라진 것 하나는 확인했다: 상자 `Obstacle1/Cube (9)` 가 급커브(지그재그 바로 앞)에서 주행자의 선 15 cm 옆에 서 있다 (12/01 새벽에는 가장 가까운 상자가 56 cm 였다).
이 상자를 Play 중에만 끄고 다섯 번 달리면: 한 바퀴 58.0 – 58.5 s 와 정지선 2 / 2 는 그대로, 지그재그 콘까지는 1.3 – 3.2 cm (중앙 2.5) 로 조금 넓어진다.
다섯 번 중 한 번은 51 s 에 터널에서 코스를 벗어났고 한 번은 터널에서 흰 선을 2.8 s 밟았다 (상자가 있을 때의 다섯 번에는 없던 일. 횟수가 적어 상자 탓인지는 모른다).
즉 이 상자는 지그재그 여유의 일부만 설명하고, 한 바퀴 시간과 정지 위치의 차이는 설명하지 못한다.
**같은 장면으로 2022.3 에서 달린 기록이 없어 확인하지 못했다.** 2022.3 원본을 지웠으므로 같은 장면의 2022.3 주행으로 가리는 길은 이제 없다.
남은 단서는 `Logs/unity2022.3_last/` (12/01 낮의 2022.3 지도와 카메라 기록) 와 11/30 의 주행 기록이다. 앞으로의 기준은 6.6 에서 잰 값이다.

## Unity CLI 로 에디터 다루기

`unity` = `%LOCALAPPDATA%\Unity\bin\unity.exe` (1.0.1). 안내서는 CLI 안에 있다: `unity skill show`, `unity skill show --path references/playmode-verification-loop.md` 등.
에디터가 열려 있으면 (`unity status` 가 `ready`) 아래가 된다. 프로젝트는 `--project-path D:\SIMULATION\AutoDRIVE` 또는 `UNITY_PROJECT_PATH` 로 지정한다.

    unity open D:\SIMULATION\AutoDRIVE                                # 창 모드로 연다
    unity status --until-ready --project-path D:\SIMULATION\AutoDRIVE # 준비될 때까지 기다린다
    unity close D:\SIMULATION\AutoDRIVE --if-saved                    # 저장 안 된 것이 없을 때만 닫는다
    unity command editor status                                       # playMode, compiling
    unity command editor set_auto_tick                                # 창에 초점이 없어도 프레임이 돌게 (끄기: -- --enabled false)
    unity command editor.playmode start   /  stop
    unity command script eval -- --file <파일.cs>                      # 에디터 안에서 C# 실행 (계층 구조 조회, 버튼 누르기 ...)
    unity command console get -- --since <cursor> --level error       # 콘솔 (console clear 는 쓰지 않는다)
    unity command scene open -- --path "Scenes/Auto_Project_F1TENTH/F1TENTH_Simulation ver2"

Connect 와 Autonomous 는 장면의 `SocketConnection.ToggleSocketConnection()` 과 `DrivingMode.ToggleDrivingMode()` 를 `script eval` 로 부르면 된다.

이번에 걸린 것:

- **컴파일이 끝나기 전에 Play 에 들어가면 안 된다.** Play 도중 스크립트가 다시 로드되면 `RealCarTrack` 의 정적 상태가 지워져 트랙 확대(1.209 배)가 한 번 더 적용되고
  (0.121 → 0.146), Play 를 멈춘 뒤에도 열린 장면에서 Floor·차·조명이 (+124.95, +143.76) 옮겨진 채로 남았다. 디스크의 장면 파일은 멀쩡해서 다시 열면 돌아온다.
  `unity command editor status` 의 `compiling` 이 false 인 것을 보고 Play 를 건다. (2022.3 에서도 Play 중 재컴파일은 Socket 을 깨뜨렸다: `tools/teach/README.md`.)
- **대화상자에서 멈춘 에디터를 강제로 닫으면 `Library` 가 깨진다** ("Corrupted Library Detected"; 지우고 다시 임포트, 15 분). 컴파일 오류를 잡는 동안에는
  `unity open <프로젝트> --batchmode --accept-upgrades --until-ready` 로 연다: 창과 대화상자 없이 컴파일하고, 오류가 있으면 스스로 끝나며 `Logs/Editor.log` 에 오류가 남는다.
- **약관 창("Unity Editor Software Terms")은 사람이 누른다.** 새 에디터 버전을 처음 열 때 한 번.
- 6.6 에디터는 로그를 프로젝트의 `Logs/Editor.log` 에 쓴다 (2022.3 은 `%LOCALAPPDATA%\Unity\Editor\Editor.log`).
- PowerShell 에서 JSON·C# 을 인자로 넘기면 따옴표가 벗겨진다. C# 은 파일로 (`--file`), WSL 쪽은 스크립트 파일로.

## 남은 일

- Unity 2022.3.62f3 에디터 (C: 8.1 GB) 와 빈 `6000.5.10f1` 폴더는 아직 설치돼 있다. 지울지는 사용자 결정 (Unity Hub 의 Installs 에서)
- 주행자의 지그재그 여유: 한 바퀴 주행에서 차체 모서리가 차선 중앙에서 33.9 – 35.2 cm (네 번, 조향 170 °/s·0.06) 로, 검사 기준 35.0 까지 1 cm 가 안 남는다
  (2022.3·조향 200 °/s·0.05 의 한 바퀴 60 번은 33.6 – 34.6 cm). 데이터를 다시 만들 때 탈락이 늘면 주행자의 지그재그 경로나 기준을 본다
- 바닥 색상 묶음 만들기: 경우와 노출 방식은 정하고 쟀다 (`SIM_REAL_CALIBRATION.md` "바닥 색상 경우": 자동 노출 + 상한 EV 9). 급커브의 상자 `Obstacle1/Cube (9)` 때문에
  `teach_many.py` 가 시작하지 않는다: 상자를 옮길지 사용자 결정을 기다린다
- GitHub 에 올릴 때: `Assets` 는 9.8 GB 이고 이 장면이 쓰는 것은 170 개 파일 0.05 GB 다 (Off-Road Terrain 4.7 GB, Windridge City 1.1 GB, LLM 바이너리 0.8 GB 등은 쓰지 않는다).
  100 MB 를 넘는 파일은 LLM 플러그인 DLL 하나 (214 MB)
