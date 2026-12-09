// Generator for clean_ws/structure_now.tldr (tldraw file, validated with @tldraw/tlschema). See README.md.
// Five diagrams: 1 node/topic graph, 2 folders, 3 command path, 4 what each command starts, 5 sim data flow.
const fs = require('fs');
const { createTLSchema } = require('@tldraw/tlschema');
const { getIndices } = require('@tldraw/utils');

const schema = createTLSchema();
const PAGE = 'page:page';
const records = [
  { id: 'document:document', typeName: 'document', gridSize: 10, name: '', meta: {} },
  { id: PAGE, typeName: 'page', name: 'structure_now', index: 'a1', meta: {} },
];
const shapes = [];
const boxes = {};

function geo(kind, key, x, y, w, h, text, color, opts = {}) {
  boxes[key] = { x, y, w, h };
  shapes.push({
    id: 'shape:' + key, typeName: 'shape', type: 'geo', x, y, rotation: 0, parentId: PAGE,
    isLocked: false, opacity: 1, meta: {},
    props: { geo: kind, w, h, color, labelColor: 'black', fill: opts.fill || 'semi', dash: opts.dash || 'solid',
             size: 's', font: 'sans', align: opts.align || 'middle', verticalAlign: opts.valign || 'middle',
             growY: 0, url: '', text, scale: 1 },
  });
}
// every box says what it is on its first line
const tagged = (tag) => (key, x, y, w, h, text, color, opts) =>
  geo('rectangle', key, x, y, w, h + 25, tag + '\n' + text, color, opts);
const rosnode = tagged('[ROS 2 노드]');
const hardware = tagged('[하드웨어]');
const tool = tagged('[도구]');
const topic = (key, x, y, w, text, opts = {}) => geo('oval', key, x, y, w, 115, '[topic]\n' + text, 'yellow', opts);
const block = (key, x, y, w, h, text, color, opts) => geo('rectangle', key, x, y, w, h, text, color, opts);
// a container: label at the top-left, children are drawn on top of it
const frame = (key, x, y, w, h, text, color, opts = {}) =>
  geo('rectangle', key, x, y, w, h, text, color, { fill: 'none', valign: 'start', align: 'start', ...opts });
function text(key, x, y, w, body, size = 's', color = 'black') {
  shapes.push({
    id: 'shape:' + key, typeName: 'shape', type: 'text', x, y, rotation: 0, parentId: PAGE,
    isLocked: false, opacity: 1, meta: {},
    props: { color, size, font: 'sans', textAlign: 'start', w, text: body, scale: 1, autoSize: false },
  });
}
const bindings = [];
let arrowCount = 0;
function arrow(from, to, color = 'black', opts = {}) {
  const a = boxes[from], b = boxes[to];
  const sx = a.x + a.w / 2, sy = a.y + a.h / 2, ex = b.x + b.w / 2, ey = b.y + b.h / 2;
  const id = 'shape:arrow' + (++arrowCount);
  shapes.push({
    id, typeName: 'shape', type: 'arrow', x: sx, y: sy, rotation: 0, parentId: PAGE,
    isLocked: false, opacity: 1, meta: {},
    props: { dash: opts.dash || 'solid', size: 's', fill: 'none', color, labelColor: color, bend: opts.bend || 0,
             start: { x: 0, y: 0 }, end: { x: ex - sx, y: ey - sy }, arrowheadStart: 'none', arrowheadEnd: 'arrow',
             text: opts.label || '', labelPosition: 0.5, font: 'sans', scale: 1 },
  });
  for (const [terminal, target] of [['start', from], ['end', to]]) {
    bindings.push({
      id: 'binding:' + id.slice(6) + terminal, typeName: 'binding', type: 'arrow', fromId: id, toId: 'shape:' + target,
      meta: {}, props: { terminal, normalizedAnchor: { x: 0.5, y: 0.5 }, isExact: false, isPrecise: false },
    });
  }
}
const PLANNED = { dash: 'dashed' };

// =================================================================== title
text('title', 0, 0, 2700, 'clean_ws 현재 ROS 2 구조 (structure_now)', 'xl');
text('subtitle', 0, 70, 2700,
  '기준: 2026-11-30, 4단계 주행 노드(drive_core)까지 구현 + 시뮬레이션 전용 노드(unity_vesc, sim_truth, sim_bev, teacher). ' +
  '1번 그림은 drive_core 를 반영했다. 2–4번 그림에는 clean_drive 폴더와 새 명령(drive, all, bench, watch)이 아직 없다.\n' +
  'ROS_DOMAIN_ID=42, ROS_LOCALHOST_ONLY=1 (레거시는 도메인 2). 구조가 바뀌면 이 파일을 같이 고친다.\n' +
  '읽는 법: 상자 첫 줄에 종류가 적혀 있다. [ROS 2 노드] 네모, [topic] 노란 타원, [하드웨어], [도구], [폴더].\n' +
  '[ROS 2 노드] → [topic] 화살표는 발행, [topic] → [ROS 2 노드] 화살표는 구독.\n' +
  '실선 = 지금 동작함 / 점선 = 아직 없음(예정). 회색 = 하드웨어·도구, 초록 = 원본 그대로 쓰는 드라이버, 파랑 = clean_ws 노드, 빨강 = 정지 입력.', 's');

// =================================================================== 1. node / topic graph
text('h1', 0, 215, 2000, '1. 전체 노드 · 토픽 그래프', 'l');
const C0 = 0, C1 = 380, C2 = 760, C3 = 1140, W = 320, Y1 = 290;
hardware('hw_oak', C0, Y1, W, 80, 'OAK-D Lite 카메라', 'grey');
hardware('hw_lidar', C1, Y1, W, 80, 'SLLIDAR T1', 'grey');
hardware('hw_joy', C2, Y1, W, 80, '조이스틱', 'grey');
rosnode('camera', C0, Y1 + 180, W, 120, 'camera_node  [시험 전용]\nclean_drivers/camera/\nOAK 를 프로세스 안에서 직접 엶', 'blue');
rosnode('sllidar', C1, Y1 + 180, W, 120, 'sllidar_node  [C++]\nthird_party/sllidar_ros2', 'green');
rosnode('joy', C2, Y1 + 180, W, 120, 'joy_node  [C++]\n/opt/ros/humble (apt)\n데드맨 = 버튼 8+9', 'green');
rosnode('estop', C3, Y1 + 180, W, 120, 'estop_keyboard\nclean_drivers/estop_keyboard/\nSPACE = 정지, r = 해제 요청', 'red');
topic('t_debug', C0, Y1 + 400, W, '/clean/debug/camera/compressed\nCompressedImage, 30 Hz');
topic('t_scan', C1, Y1 + 400, W, '/scan\nLaserScan, 30 Hz');
topic('t_joy', C2, Y1 + 400, W, '/joy\nJoy, ~46 Hz');
topic('t_estop', C3, Y1 + 400, W, '/estop\nBool (True = 정지 래치)');
tool('viewer', C0, Y1 + 610, W, 90, '뷰어 (선택)\nrqt_image_view, ros2 topic hz', 'grey', { fill: 'none' });
rosnode('drive', C1, Y1 + 590, W, 130, 'drive_core  [Python, 10 Hz]\nclean_drive/drive_core/\n카메라 + LiDAR + 속도 → 모델 → 조향각, 속도\n(/clean/vesc/state 의 DEADMAN·ESTOP 도 읽음)', 'blue');
topic('t_cmd', C2, Y1 + 610, W, '/ackermann_cmd\nAckermannDriveStamped, 10 Hz');
topic('t_dstate', C0, Y1 + 830, W, '/clean/drive/state\nDriveState, 2 Hz');
tool('watch', C0, Y1 + 1060, W, 90, '주행 중 감시\nrun_clean.sh watch', 'grey', { fill: 'none' });
rosnode('bridge', C3, Y1 + 590, 400, 130, 'vesc_bridge  [Python, 50 Hz]\nclean_drivers/vesc_bridge/\n조향각·속도 → 서보·duty\n안전 게이트가 여기 하나에만 있음', 'blue');
topic('t_core', 640, Y1 + 830, W, '/sensors/core\nVescStateStamped (속도 측정)');
topic('t_duty', 1000, Y1 + 830, W, '/commands/motor/duty_cycle\nFloat64, 50 Hz');
topic('t_servo', 1340, Y1 + 830, W, '/commands/servo/position\nFloat64, 50 Hz');
topic('t_state', 1700, Y1 + 830, 300, '/clean/vesc/state\nVescBridgeState, 10 Hz');
rosnode('vesc_driver', 1000, Y1 + 1050, 660, 110, 'vesc_driver_node  [C++]\nthird_party/vesc/vesc_driver\nduty 한계 ±0.09, 서보 0–0.95', 'green');
tool('monitor', 1700, Y1 + 1060, 300, 90, '모니터링\nros2 topic echo, run_clean.sh probe', 'grey', { fill: 'none' });
hardware('hw_vesc', 1000, Y1 + 1260, 660, 80, 'VESC → 구동 모터 + 조향 서보', 'grey');

arrow('hw_oak', 'camera', 'grey', { label: 'USB (DepthAI)' });
arrow('hw_lidar', 'sllidar', 'grey', { label: 'UDP 192.168.11.2:8089' });
arrow('hw_joy', 'joy', 'grey', { label: '/dev/input/js0' });
arrow('vesc_driver', 'hw_vesc', 'grey', { label: '시리얼 /dev/ttyACM0' });
arrow('camera', 't_debug', 'blue');
arrow('t_debug', 'viewer', 'grey');
arrow('hw_oak', 'drive', 'blue', { label: 'USB (DepthAI), 주행 때는\ndrive_core 가 직접 엶\n(ROS 토픽 아님)' });
arrow('sllidar', 't_scan', 'green');
arrow('t_scan', 'drive', 'blue', { label: '틱마다\n가장 새 것 1개' });
arrow('t_core', 'drive', 'blue');
arrow('drive', 't_dstate', 'blue');
arrow('t_dstate', 'watch', 'grey');
arrow('joy', 't_joy', 'green');
arrow('t_joy', 'bridge', 'blue');
arrow('estop', 't_estop', 'red');
arrow('t_estop', 'bridge', 'red');
arrow('drive', 't_cmd', 'blue');
arrow('t_cmd', 'bridge', 'blue');
arrow('bridge', 't_duty', 'blue', { label: 'arm:=true\n일 때만' });
arrow('bridge', 't_servo', 'blue', { label: 'arm:=true\n일 때만' });
arrow('t_duty', 'vesc_driver', 'green');
arrow('t_servo', 'vesc_driver', 'green');
arrow('vesc_driver', 't_core', 'green');
arrow('t_core', 'bridge', 'blue');
arrow('bridge', 't_state', 'blue');
arrow('t_state', 'monitor', 'grey');

// =================================================================== 2. folders (big block = folder)
const FY = 1760;
text('h2', 0, FY, 2700, '2. 폴더 → 노드  (큰 상자 = 폴더, 안의 작은 상자 = 그 안에 든 폴더·파일)', 'l');
const OY = FY + 70;
frame('d_root', 0, OY, 4195, 810, '[폴더]  ~/clean_ws/', 'grey');
// top-level files and folders
let ly = OY + 60;
const left = (key, h, body, color = 'grey') => { block(key, 30, ly, 320, h, body, color); ly += h + 12; };
left('d_run', 70, 'run_clean.sh\n격리 실행기 (check, drivers, camera, …)');
left('d_build', 70, 'build_clean.sh\n격리 빌드');
left('d_bat', 70, 'sim_start.bat, sim_stop.bat\nWindows 에서 더블클릭: sim 켜기 / 끄기');
left('d_tldr', 70, 'README.md\nstructure_now.tldr  (이 그림)');
left('d_docs', 95, '[폴더] docs/\nARCHITECTURE.md\nSIM_REAL_CALIBRATION.md');
left('d_tools', 280, '[폴더] tools/\ndiag_readonly.sh, import_third_party.sh\nsim_up.sh, sim_start.sh, sim_replay.sh\nunity_ack_proxy.py\nperf_probe.py, bridge_selftest.py\nbag_frame.py, shell_rc.bash\n[폴더] dataset/   기록 → 시간 맞춘 데이터\n[폴더] sim_calib/   Unity 차 ↔ 실차 비교\n[폴더] teach/   학습데이터 만들기 (6번)\n[폴더] structure_map/   이 그림을 만드는 스크립트');
frame('d_src', 380, OY + 50, 3785, 745, '[폴더]  src/    colcon 패키지가 여기에 있다', 'grey');
const PY = OY + 110, PH = 665;
// --- clean_drivers
frame('d_drivers', 400, PY, 1090, PH, '[폴더 · 패키지]  clean_drivers/     노드 폴더의 실제 위치: clean_drivers/clean_drivers/<노드 폴더>/', 'blue');
const nodeFolder = (key, x, label, files) => {
  const step = files.length > 4 ? 64 : 78;            // five files still fit in the folder frame
  frame(key, x, PY + 60, 340, 400, '[폴더 = ROS 2 노드]\n' + label, 'blue', { fill: 'semi' });
  files.forEach((body, i) => block(key + '_f' + i, x + 20, PY + 60 + 78 + i * step, 300, step - 12, body, 'light-blue', { fill: 'solid' }));
};
nodeFolder('d_n_bridge', 420, 'vesc_bridge/  → 실행 파일 vesc_bridge',
  ['node.py\nROS 배선만 (구독·발행·타이머)', 'safety.py\n정지 판정', 'vesc_math.py\n속도→duty, 조향각→서보', 'README.md\n입출력·파라미터·시험 위치']);
nodeFolder('d_n_estop', 775, 'estop_keyboard/  → 실행 파일 estop_keyboard',
  ['node.py\n키 입력 → /estop', 'README.md']);
nodeFolder('d_n_camera', 1130, 'camera/  → 실행 파일 camera_node',
  ['node.py\ncamera_node (시험 전용)', 'frame_source.py\nOAK 직접 열기 / sim JPEG 읽기', 'README.md']);
block('d_test', 420, PY + 480, 1050, 70, '[폴더] test/\nvesc_bridge/, camera/   노드 폴더와 같은 이름의 단위시험 (pytest)', 'blue', { fill: 'none' });
block('d_setup', 420, PY + 565, 1050, 70, 'setup.py, package.xml\n실행 파일 이름(vesc_bridge, estop_keyboard, camera_node)을 여기서 등록', 'blue', { fill: 'none' });
// --- clean_msgs
frame('d_msgs', 1510, PY, 330, PH, '[폴더 · 패키지]\nclean_msgs/     메시지 형식', 'violet');
frame('d_msg', 1525, PY + 75, 300, 320, '[폴더] msg/', 'violet');
block('d_msg0', 1540, PY + 125, 270, 70, 'VescBridgeState.msg\n/clean/vesc/state 의 형식', 'light-violet', { fill: 'solid' });
block('d_msg1', 1540, PY + 207, 270, 80, 'DriveState.msg\n주행부용 (발행자 아직 없음)', 'light-violet', { fill: 'solid' });
block('d_msg2', 1540, PY + 299, 270, 80, 'SimTruth.msg\n/sim/truth 의 형식 (시뮬레이션 전용)', 'light-violet', { fill: 'solid' });
// --- clean_bringup
frame('d_bringup', 1860, PY, 400, PH, '[폴더 · 패키지]\nclean_bringup/     런치 + 설정', 'orange');
frame('d_launch', 1875, PY + 75, 370, 258, '[폴더] launch/', 'orange');
block('d_l0', 1890, PY + 122, 340, 60, 'drivers.launch.py\n드라이버 + vesc_bridge', 'orange');
block('d_l1', 1890, PY + 190, 340, 60, 'camera_test.launch.py\ncamera_node', 'orange');
block('d_l2', 1890, PY + 258, 340, 60, 'teach.launch.py  (sim 전용)\nsim_truth + sim_bev + teacher', 'orange');
frame('d_config', 1875, PY + 345, 370, 310, '[폴더] config/', 'orange');
['car.yaml, sim.yaml\nclean 노드 파라미터 (프로파일)', 'car_vesc_driver.yaml\nvesc_driver_node 설정 (팀 값)',
 'car_sllidar.yaml\nsllidar_node 설정 (T1, UDP)', 'sim_sensors_clean.yaml\n기존 sim 노드용 설정 사본']
  .forEach((body, i) => block('d_c' + i, 1890, PY + 390 + i * 65, 340, 58, body, 'orange'));
// --- third_party
frame('d_third', 2280, PY, 370, PH, '[폴더]\nthird_party/     원본 복사본, 수정 금지', 'green');
['vesc/vesc_msgs/\n[패키지] VESC 메시지 형식', 'vesc/vesc_driver/\n[패키지] → ROS 2 노드 vesc_driver_node',
 'sllidar_ros2/\n[패키지] → ROS 2 노드 sllidar_node', 'MANIFEST.sha256\n출처 경로와 파일별 해시']
  .forEach((body, i) => block('d_t' + i, 2295, PY + 80 + i * 92, 340, 78, body, 'green'));

// --- clean_sim (simulation only)
frame('d_sim', 2670, PY, 1475, PH, '[폴더 · 패키지]  clean_sim/     시뮬레이션 전용 노드 (실차에는 없다)', 'blue');
nodeFolder('d_n_uvesc', 2690, 'unity_vesc/  → 실행 파일 unity_vesc',
  ['node.py\nROS 배선만', 'command_map.py\nduty→스로틀, 서보→조향', 'frame_link.py\nreceiver.py 와의 로컬 소켓', 'README.md']);
nodeFolder('d_n_truth', 3055, 'sim_truth/  → 실행 파일 sim_truth',
  ['node.py\nROS 배선만', 'truth_link.py\nUnity 의 정답 줄 → 숫자, 좌표 변환', 'README.md']);
nodeFolder('d_n_bev', 3420, 'sim_bev/  → 실행 파일 sim_bev',
  ['node.py\nROS 배선만', 'bev_link.py\nUnity 의 바이트 열 → JPG 한 장씩', 'README.md']);
nodeFolder('d_n_teacher', 3785, 'teacher/  → 실행 파일 teacher',
  ['node.py\nROS 배선만 (10 Hz 판단)', 'route.py\n지도 → 따라갈 선, 속도 한계', 'driving.py\n조향·속도 판단, 빨간불·앞차 규칙',
   'pushes.py\n가끔 선 옆으로 보냈다 데려오기', 'README.md']);
block('d_sim_test', 2690, PY + 480, 705, 70, '[폴더] test/\nunity_vesc/, sim_truth/, sim_bev/, teacher/', 'blue', { fill: 'none' });
block('d_sim_port', 3420, PY + 480, 705, 70, 'unity_port.py\nUnity 가 붙는 로컬 포트 (sim_truth 와 sim_bev 가 같이 쓴다)', 'light-blue', { fill: 'solid' });

// =================================================================== 3. command path
const GY = FY + 960;
text('h3', 0, GY, 2700, '3. 명령이 바퀴까지 가는 길', 'l');
text('h3_sub', 0, GY + 55, 2700,
  '왼쪽에서 오른쪽으로 읽는다. 파란 점선 틀 안은 [ROS 2 노드] vesc_bridge 가 50 Hz 마다 한 번씩 하는 일이고, ' +
  '틀 안 상자의 첫 줄에 그 일을 하는 파일 이름이 있다.', 's');
const R0 = GY + 130;
frame('f_frame', 390, R0, 1170, 590, '[ROS 2 노드]  vesc_bridge   (clean_drivers/vesc_bridge/, 50 Hz 마다 ②→③→④)', 'blue', { dash: 'dashed' });
topic('f_estop', 0, R0 + 40, 320, '/estop\nTrue = 정지 요청');
topic('f_cmd', 0, R0 + 230, 320, '① /ackermann_cmd\n속도 [m/s], 조향각 [rad]');
topic('f_joy', 0, R0 + 420, 320, '/joy\n데드맨 버튼 8+9');
block('f_gate', 430, R0 + 215, 300, 150, '[판정 · safety.py]\n② 정지해야 하나?\nESTOP > DEADMAN > CMD_TIMEOUT\n(하나도 아니면 RUNNING)', 'orange');
block('f_stop', 820, R0 + 70, 330, 120, '[정지 · node.py]\n③-a  duty 0, 서보 중앙\n속도 제어기 초기화', 'red');
block('f_run', 820, R0 + 390, 330, 150, '[계산 · vesc_math.py]\n③-b  속도 → duty\n(1112 피드포워드 + PI, 0–0.09)\n조향각 → 서보 (0.455 / 0.0 / 0.94)', 'blue');
block('f_arm', 1230, R0 + 230, 290, 120, '[판정 · node.py]\n④ arm 파라미터가\ntrue 인가?', 'orange');
topic('f_state', 1640, R0 + 40, 340, '/clean/vesc/state\n상태와 계산값 (항상, 10 Hz)');
geo('oval', 'f_out', 1640, R0 + 220, 340, 140, '[topic]\n⑤ /commands/motor/duty_cycle\n/commands/servo/position\n(50 Hz)', 'yellow');
rosnode('f_driver', 2060, R0 + 225, 300, 105, '⑥ vesc_driver_node\n명령을 시리얼로 전송', 'green');
hardware('f_vesc', 2440, R0 + 225, 260, 105, '⑦ VESC → 모터 + 서보\n바퀴가 움직임', 'grey');
topic('f_core', 2060, R0 + 440, 320, '⑧ /sensors/core\n측정 속도 (되먹임)');
arrow('f_cmd', 'f_gate', 'blue', { label: '명령 도착 시각' });
arrow('f_estop', 'f_gate', 'red');
arrow('f_joy', 'f_gate', 'green');
arrow('f_gate', 'f_stop', 'red', { label: 'ESTOP / DEADMAN /\nCMD_TIMEOUT' });
arrow('f_gate', 'f_run', 'blue', { label: 'RUNNING' });
arrow('f_stop', 'f_arm', 'red');
arrow('f_run', 'f_arm', 'blue');
arrow('f_arm', 'f_state', 'blue', { label: '항상' });
arrow('f_arm', 'f_out', 'blue', { label: 'true\n일 때만' });
arrow('f_out', 'f_driver', 'green');
arrow('f_driver', 'f_vesc', 'grey', { label: '/dev/ttyACM0' });
arrow('f_driver', 'f_core', 'green');
arrow('f_core', 'f_run', 'blue', { label: 'PI 의 입력' });

// =================================================================== 4. what each command starts
const SY = GY + 830;
text('h4', 0, SY, 2700, '4. 실행: 어떤 명령이 무엇을 띄우나', 'l');
text('h4_sub', 0, SY + 55, 2700,
  '왼쪽에서 오른쪽으로: [명령] → 공통 검사 → [런치] 또는 프로그램 → 뜨는 것. 실차는 <car|sim> 자리에 car, 시뮬레이션은 sim 을 쓴다.', 's');
const ry = (i) => SY + 130 + i * 170;
const cmd = (key, i, body) => block(key, 0, ry(i), 400, 100, '[명령]\n' + body, 'black', { fill: 'none' });
cmd('r_c0', 0, './run_clean.sh <car|sim> drivers');
cmd('r_c1', 1, './run_clean.sh <car|sim> camera');
cmd('r_c2', 2, './run_clean.sh <car|sim> estop');
cmd('r_c3', 3, './run_clean.sh <car|sim> probe');
cmd('r_c4', 4, 'tools/sim_up.sh nodes     (sim 전용)');
cmd('r_c5', 5, 'tools/sim_up.sh receiver  (sim 전용)');
cmd('r_c6', 6, 'tools/sim_up.sh sensors   (sim 전용,\nUnity 실차 모델을 쓸 때 nodes 대신)');
cmd('r_c7', 7, 'tools/sim_start.sh   (sim 전용)\n한 번에 켜기.  끄기: sim_start.sh stop');
block('r_l7', 850, ry(7), 520, 100, '[묶음 · 아래 셋을 차례로 실행]\ntools/sim_up.sh receiver,  tools/sim_up.sh sensors,\n./run_clean.sh sim drivers unity_car_model:=true arm:=true', 'green');
cmd('r_c8', 8, 'tools/sim_replay.sh <구간>   (sim 전용)\nUnity 차를 실차 기록과 비교');
cmd('r_c9', 9, 'tools/teach/teach_drive.sh [초] [이름]\n(sim 전용) 학습데이터용 주행 한 번');
block('r_l9', 850, ry(9), 760, 100, '[묶음]  sim_start.sh arm:=true require_deadman:=false (안 떠 있으면)  →  차·장면을 출발 상태로\n→  teach.launch.py (sim_truth + sim_bev + teacher) + ros2 bag record  →  check_drive.py  →  make_samples.py   (6번 그림)', 'green');
arrow('r_c9', 'r_l9', 'green');
cmd('r_c10', 10, 'tools/teach/teach_many.py <횟수> [묶음 이름]\n(sim 전용) 조건을 바꿔 가며 여러 번');
block('r_l10', 850, ry(10), 760, 100, '[묶음]  주행마다: unity_setting.py 로 다른 차 속도·빨간불 길이·출발 자세를 바꾸고\n→  teach_drive.sh (밀기 켬/끔)   끝나면 Unity 값을 되돌리고 summary.json', 'green');
arrow('r_c10', 'r_l10', 'green');
tool('r_l8', 850, ry(8), 520, 100, 'tools/sim_calib/replay.py  (+ steer_sweep.py, latency.py)\n실차 기록의 duty·서보를 /commands/... 로 직접 발행하고\nUnity 의 속도·요레이트를 실차와 비교 (arm:=false 필요)', 'grey', { fill: 'none' });
block('r_l6', 850, ry(6), 340, 100, '[기존 실행 스크립트 · 수정 안 함]\nrun_joystick.sh, run_lidar.sh,\nrun_oak.sh', 'green');
frame('r_g6', 1270, ry(6) - 45, 810, 160, '띄우는 것 (sim_vesc 는 빠짐: unity_vesc 가 그 자리를 맡음)', 'green', { dash: 'dashed' });
['sim_joystick', 'sim_lidar', 'sim_oak']
  .forEach((body, i) => rosnode('r_n6' + i, 1290 + i * 262, ry(6) - 5, 245, 80, body + '\n(기존 sim)', 'green'));
block('r_check', 480, ry(0), 290, 3 * 170 + 100,
  '[공통 · run_clean.sh]\n① env -i 로 환경 격리\n② /opt/ros/humble 과\nclean_ws 만 source\n③ ROS_DOMAIN_ID=42\n④ 다른 ROS 프로세스,\nVESC·OAK 점유 검사\n(drivers, camera 만)\n\n막히면 exit 2,\n아무것도 띄우지 않음', 'orange');
block('r_l0', 850, ry(0), 340, 100, '[런치]\nclean_bringup/launch/\ndrivers.launch.py', 'orange');
block('r_l1', 850, ry(1), 340, 100, '[런치]\nclean_bringup/launch/\ncamera_test.launch.py', 'orange');
tool('r_probe', 850, ry(3), 340, 75, 'tools/perf_probe.py\n토픽 주기 + 프로세스별 CPU 측정', 'grey', { fill: 'none' });
block('r_l4', 850, ry(4), 340, 100, '[기존 런치 · 수정 안 함]\nsim_sensors.launch.py\n설정: sim_sensors_clean.yaml', 'green');
block('r_l5', 850, ry(5), 340, 100, '[기존 프로그램 · ROS 아님]\nreceiver.py  (포트 4566)\n+ tools/unity_ack_proxy.py (4567)', 'green');
frame('r_g0', 1270, ry(0) - 45, 1335, 160, '이 런치가 띄우는 것', 'blue', { dash: 'dashed' });
[['sllidar_node\n(car 에서만)', 'green'], ['vesc_driver_node\n(car 에서만)', 'green'], ['joy_node\n(car 에서만)', 'green'],
 ['vesc_bridge\n(car, sim 둘 다)', 'blue'], ['unity_vesc  (sim,\nunity_car_model:=true)', 'blue']]
  .forEach(([body, color], i) => rosnode('r_n0' + i, 1290 + i * 262, ry(0) - 5, 245, 80, body, color));
rosnode('r_n1', 1290, ry(1), 245, 75, 'camera_node', 'blue');
rosnode('r_n2', 1290, ry(2), 245, 75, 'estop_keyboard', 'red');
frame('r_g4', 1270, ry(4) - 45, 1070, 160, '이 런치가 띄우는 것 (기존 sim 노드, 도메인 42)', 'green', { dash: 'dashed' });
['sim_joystick', 'sim_lidar', 'sim_oak', 'sim_vesc']
  .forEach((body, i) => rosnode('r_n4' + i, 1290 + i * 262, ry(4) - 5, 245, 80, body + '\n(기존 sim)', 'green'));
block('r_unity', 1290, ry(5), 320, 100, '[외부 프로그램]\nUnity AutoDRIVE (Windows)', 'grey');
for (const i of [0, 1, 2, 3]) arrow('r_c' + i, 'r_check', 'black');
arrow('r_check', 'r_l0', 'orange', { label: 'drivers' });
arrow('r_check', 'r_l1', 'orange', { label: 'camera' });
arrow('r_check', 'r_n2', 'red', { label: 'estop (런치 없이 바로 실행)' });
arrow('r_check', 'r_probe', 'grey', { label: 'probe' });
arrow('r_l0', 'r_g0', 'blue');
arrow('r_l1', 'r_n1', 'blue');
arrow('r_c4', 'r_l4', 'green', { label: '도메인 42,\nLOCALHOST_ONLY=1 로' });
arrow('r_l4', 'r_g4', 'green');
arrow('r_c5', 'r_l5', 'green');
arrow('r_l5', 'r_unity', 'grey', { label: 'Socket.IO :4567\n(proxy 를 거쳐)' });
arrow('r_c6', 'r_l6', 'green', { label: '도메인 42 로' });
arrow('r_l6', 'r_g6', 'green');
arrow('r_c7', 'r_l7', 'green');
arrow('r_c8', 'r_l8', 'grey', { label: 'run_clean.sh sim exec' });

// =================================================================== 5. simulation data flow
const UY = SY + 130 + 11 * 170 + 40;
text('h5', 0, UY, 2700, '5. 시뮬레이션에서 데이터가 흐르는 방향', 'l');
text('h5_sub', 0, UY + 55, 2700,
  '실차에서는 sim 노드 자리에 sllidar_node, joy_node, vesc_driver_node 가 같은 토픽 이름으로 들어온다 (1번 그래프). ' +
  '그래서 오른쪽의 clean_ws 노드는 실차와 시뮬레이션에서 코드가 같다.', 's');
const uy = (i) => UY + 130 + i * 150;
block('u_unity', 0, uy(0), 300, 4 * 150 + 115,
  '[외부 프로그램]\nUnity AutoDRIVE\n(Windows)\n\n가상 차량과 트랙\n\nVehicleController 의\n"Real Car Model" 이\n켜져 있으면 duty 에 대한\n속도 응답과 조향 반응\n(실측값)이 여기서\n계산되고, 앞 카메라가\n실차 카메라의 위치·\n각도·렌즈로 놓인다\n\n값: StreamingAssets/\nreal_car.json', 'grey');
block('u_recv', 420, uy(0), 300, 4 * 150 + 115, '[기존 프로그램 · ROS 아님]\nreceiver.py  (포트 4566)\n\nUnity 와 sim 노드\n사이를 중계\n\n\n앞단 (포트 4567):\n[도구] unity_ack_proxy.py\n받은 데이터에 즉시 ACK,\n내용은 그대로 전달\n(없으면 영상이 실린\n메시지마다 60 ms 지연)', 'green');
rosnode('u_lidar', 860, uy(0), 300, 90, 'sim_lidar  (기존 sim)', 'green');
rosnode('u_oak', 860, uy(1), 300, 90, 'sim_oak  (기존 sim)\nUnity 영상을 그대로 전달', 'green');
rosnode('u_joy', 860, uy(2), 300, 90, 'sim_joystick  (기존 sim)\nUnity 창에서 Q+E = 데드맨', 'green');
rosnode('u_vesc', 860, uy(3), 300, 240,
  'unity_vesc  (clean_sim)\nduty·서보를 계산 없이 전달\n(바뀌면 즉시)\n스로틀 = duty ÷ 0.09\n\n(Real Car Model 을 끄면\n기존 sim_vesc 가 이 자리)', 'blue');
topic('u_t_scan', 1280, uy(0), 380, '/scan');
topic('u_t_oak', 1280, uy(1), 380, '/oak/rgb/image_raw/compressed');
topic('u_t_joy', 1280, uy(2), 380, '/joy');
topic('u_t_core', 1280, uy(3), 380, '/sensors/core');
topic('u_t_cmd', 1280, uy(4), 380, '/commands/motor/duty_cycle\n/commands/servo/position');
rosnode('u_drive', 1780, uy(0), 360, 90, '주행부  [미구현]', 'grey', { dash: 'dashed', fill: 'none' });
rosnode('u_camera', 1780, uy(1), 360, 90, 'camera_node  [시험 전용]', 'blue');
rosnode('u_bridge', 1780, uy(2), 360, 2 * 150 + 90, 'vesc_bridge\n(실차와 같은 코드,\n프로파일만 sim)', 'blue');
arrow('u_unity', 'u_recv', 'grey', { label: '센서 값\n(Socket.IO :4567)', bend: 70 });
arrow('u_recv', 'u_unity', 'grey', { label: '스로틀·조향', bend: 70 });
arrow('u_recv', 'u_lidar', 'green', { label: '유닉스 소켓' });
arrow('u_recv', 'u_oak', 'green');
arrow('u_recv', 'u_joy', 'green');
arrow('u_recv', 'u_vesc', 'green', { bend: 40 });
arrow('u_vesc', 'u_recv', 'green', { bend: 40 });
arrow('u_lidar', 'u_t_scan', 'green');
arrow('u_t_scan', 'u_drive', 'grey', { ...PLANNED, label: '구독 예정' });
arrow('u_oak', 'u_t_oak', 'green');
arrow('u_t_oak', 'u_camera', 'blue');
arrow('u_joy', 'u_t_joy', 'green');
arrow('u_t_joy', 'u_bridge', 'blue');
arrow('u_vesc', 'u_t_core', 'green');
arrow('u_t_core', 'u_bridge', 'blue');
arrow('u_bridge', 'u_t_cmd', 'blue', { label: 'arm:=true\n일 때만' });
arrow('u_t_cmd', 'u_vesc', 'green');
tool('u_calib', 1780, uy(5), 420, 110, 'tools/sim_calib/  (replay, steer_sweep, latency)\n실차 기록을 재생해 Unity 차와 비교.\nvesc_bridge 가 arm:=false 일 때만 쓴다', 'grey', { fill: 'none' });
arrow('u_calib', 'u_t_cmd', 'grey', { label: '직접 발행' });
arrow('u_t_core', 'u_calib', 'grey', { ...PLANNED, label: '속도 읽기' });

// =================================================================== 6. making training data (simulation only)
const TY = UY + 130 + 6 * 150 + 60;
text('h6', 0, TY, 2700, '6. 학습데이터 만들기  (시뮬레이션 전용: tools/teach/teach_drive.sh, teach_many.py)', 'l');
text('h6_sub', 0, TY + 55, 3000,
  '주행자(teacher)가 Unity 의 정답 정보로 코스를 돌고, 그동안의 카메라·LiDAR 와 주행자의 판단(조향각, 속도), 위에서 본 정답 영상(BEV)을 녹화한다. ' +
  '판단은 초당 10 번이고, 나중에 학습할 모델이 낼 것과 같은 형식(/ackermann_cmd)이다. 정답 정보는 실차에 없으므로 실차를 몰 노드는 /sim/truth 와 /sim/bev/compressed 를 쓰면 안 된다.\n' +
  '밀기(push_cm): 가끔 차를 선 옆으로 몇 cm 보냈다가 데려와, 선에서 벗어난 자리의 장면을 담는다. 배울 정답은 언제나 밀기 없는 판단(/sim/teacher/decision)이다.', 's');
const ty = TY + 150;
block('t_unity', 0, ty, 300, 470, '[외부 프로그램]\nUnity AutoDRIVE\n\nSimGroundTruth.cs\n지도: Logs/sim_map.json\n실시간: 초당 50 줄\n(real_car.json truth_port)\n\nSimBevCamera.cs\n위에서 본 영상 (차의 Rearcam:\n이름만 후방, 아래를 본다)\nJPG, 초당 camera_fps 장\n(real_car.json bev_port)', 'grey');
rosnode('t_bev', 420, ty + 360, 300, 110, 'sim_bev  (clean_sim)\nUnity BEV 영상 → 토픽', 'blue');
topic('t_t_bev', 840, ty + 360, 320, '/sim/bev/compressed\n정답 영상 (JPG 720×720)');
rosnode('t_truth', 420, ty, 300, 110, 'sim_truth  (clean_sim)\nUnity 정답 → 토픽', 'blue');
topic('t_t_truth', 840, ty, 320, '/sim/truth\nSimTruth, 50 Hz');
rosnode('t_teacher', 1280, ty, 360, 150, 'teacher  (clean_sim)\n선 따라가기 + 빨간불 정지 +\n앞차와 간격 유지\n10 Hz 판단', 'blue');
topic('t_t_cmd', 1760, ty, 320, '/ackermann_cmd\n차에 보내는 명령\n= 판단 (+ 밀기), 10 Hz');
topic('t_t_dec', 1760, ty + 135, 320, '/sim/teacher/decision\n판단 = 배울 정답\n조향각 + 속도, 10 Hz');
rosnode('t_bridge', 2200, ty, 340, 110, 'vesc_bridge  (50 Hz)\narm:=true,\nrequire_deadman:=false', 'blue');
block('t_map', 420, ty + 170, 300, 80, '[파일]  sim_map.json\n트랙 조각, 콘, 정지선', 'grey', { fill: 'none' });
tool('t_bag', 1280, ty + 360, 360, 110, 'ros2 bag record\n/oak/rgb/..., /scan, 판단, 보낸 명령,\n/sim/truth, /sim/bev/..., /sensors/core', 'grey', { fill: 'none' });
tool('t_check', 1760, ty + 360, 320, 110, 'tools/teach/check_drive.py\n충돌·콘·차선·정지선·앞차·BEV·\n시계를 숫자로 검사 (통과한 주행만)', 'grey', { fill: 'none' });
tool('t_make', 2200, ty + 360, 340, 110, 'tools/teach/make_samples.py\n판단마다 한 샘플: 영상 320×180\n+ 스캔 + 정답 + BEV 한 장', 'grey', { fill: 'none' });
block('t_out', 2660, ty + 360, 340, 110, '[폴더]  /sim/DATA/train_sim/\n[<묶음>/]<이름>/\nframes.zip, bev.zip, samples.npz, meta.json', 'grey');
arrow('t_unity', 't_truth', 'grey', { label: 'TCP 127.0.0.1:4568' });
arrow('t_unity', 't_bev', 'grey', { label: 'TCP 127.0.0.1:4569' });
arrow('t_bev', 't_t_bev', 'blue');
arrow('t_t_bev', 't_bag', 'grey');
arrow('t_truth', 't_t_truth', 'blue');
arrow('t_t_truth', 't_teacher', 'blue');
arrow('t_map', 't_teacher', 'grey', { label: '시작할 때 읽음' });
arrow('t_teacher', 't_t_cmd', 'blue');
arrow('t_teacher', 't_t_dec', 'blue');
arrow('t_t_cmd', 't_bridge', 'blue');
arrow('t_bridge', 't_unity', 'grey', { label: 'duty·서보 → unity_vesc → Unity (5번 그림)', bend: -230 });
arrow('t_t_dec', 't_bag', 'grey');
arrow('t_bag', 't_check', 'grey');
arrow('t_check', 't_make', 'grey', { label: '통과' });
arrow('t_make', 't_out', 'grey');

// =================================================================== write
const indices = getIndices(shapes.length);
shapes.forEach((s, i) => { s.index = indices[i]; });
for (const r of [...records, ...shapes, ...bindings]) schema.types[r.typeName].validate(r);
const file = { tldrawFileFormatVersion: 1, schema: schema.serialize(), records: [...records, ...shapes, ...bindings] };
fs.writeFileSync(process.argv[2], JSON.stringify(file, null, 1));
const count = (type) => shapes.filter((s) => s.type === type).length;
console.log('wrote', process.argv[2], '| boxes', count('geo'), 'arrows', count('arrow'), 'texts', count('text'),
  '| canvas height', Math.max(...Object.values(boxes).map((b) => b.y + b.h)));
