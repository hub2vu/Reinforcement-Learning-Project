#!/usr/bin/env python3
"""What tools/drive_replay.sh recorded: drive_core's commands against the teacher's decisions, and how the node ran.

    ./run_clean.sh sim exec python3 tools/drive_replay_report.py log/drive_replay_<time>
"""
import os
import sys

import numpy as np
from ackermann_msgs.msg import AckermannDriveStamped

from clean_msgs.msg import DriveState, VescBridgeState

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset'))
from bag_reader import read_messages  # noqa: E402

out = sys.argv[1]
TOPICS = {'/ackermann_cmd': AckermannDriveStamped, '/sim/teacher/decision': AckermannDriveStamped,
          '/clean/drive/state': DriveState, '/clean/vesc/state': VescBridgeState}
commands, states, bridges = [], [], []
teacher = None
for topic, stamp, msg in read_messages(os.path.join(out, 'bag'), TOPICS):
    t = stamp * 1e-9
    if topic == '/sim/teacher/decision':
        teacher = (msg.drive.steering_angle, msg.drive.speed)
    elif topic == '/ackermann_cmd':
        commands.append((t, msg.drive.steering_angle, msg.drive.speed) + (teacher or (np.nan, np.nan)))
    elif topic == '/clean/drive/state':
        states.append(msg)
    else:
        bridges.append(msg)
if not commands or not states:
    sys.exit('no commands or no drive state in the recording: see drive.log')
c = np.array(commands)
modes = [s.mode for s in states]
order = list(dict.fromkeys(modes))
print(f'{len(c)} commands in {c[-1, 0] - c[0, 0]:.1f} s; modes seen: {" -> ".join(order)}; model {states[-1].model} on {states[-1].backend}')
driving = [s for s in states if s.mode in ('DRIVE', 'RED_STOP')]
if driving:
    tick = np.array([s.tick_ms_median for s in driving])
    print(f'ticks while the model drove ({len(driving)} state messages): median {np.median(tick):.1f} ms, largest {max(s.tick_ms_max for s in driving):.1f} ms; '
          f'picture {np.median([s.picture_ms for s in driving]):.1f} + policy {np.median([s.policy_ms for s in driving]):.1f} + guard {np.median([s.guard_ms for s in driving]):.1f} ms; '
          f'longest time between two commands {max(s.period_ms_max for s in states if np.isfinite(s.period_ms_max)):.0f} ms')
    print(f'late ticks {states[-1].late_ticks}, stale ticks {states[-1].stale_ticks} of {states[-1].ticks}; model steps {states[-1].model_steps}; '
          f'camera {np.median([s.camera_fps for s in driving]):.0f} fps, picture {np.median([s.camera_age_s for s in driving]) * 1e3:.0f} ms old '
          '(the replay\'s rate and age; the scan\'s age cannot be told: a replayed scan carries its old time stamp)')
both = c[np.isfinite(c[:, 3])]
moving = both[(both[:, 4] > 0.01) & (both[:, 2] > 0.01)]
if len(moving):
    print(f'against the teacher\'s newest decision at each command ({len(moving)} commands with both moving): '
          f'steering differs by {np.degrees(np.abs(moving[:, 1] - moving[:, 3]).mean()):.2f} deg on average '
          f'(95 %: {np.degrees(np.percentile(np.abs(moving[:, 1] - moving[:, 3]), 95)):.2f}), speed by {np.abs(moving[:, 2] - moving[:, 4]).mean():.3f} m/s')
stood_teacher = both[both[:, 4] <= 0.01]
if len(stood_teacher):
    print(f'while the teacher stood ({len(stood_teacher)} commands, red light): drive_core sent speed 0 in {int(np.sum(stood_teacher[:, 2] <= 0.01))}')
print(f'red-light guard: RED_STOP in {modes.count("RED_STOP")} of {len(modes)} state messages')
tail = [s for s in states if s.mode == 'STALE']
if tail:
    after = c[c[:, 0] >= c[-1, 0] - 3.0]
    print(f'after the inputs stopped: STALE ({tail[-1].reason}); the last 3 s of commands have speed {after[:, 2].max():.2f} m/s at most')
if bridges:
    print(f'vesc_bridge: {" -> ".join(dict.fromkeys(b.state for b in bridges))}; CMD_TIMEOUT in {sum(b.state == "CMD_TIMEOUT" for b in bridges)} of {len(bridges)} '
          f'state messages; largest command age {max(b.cmd_age_s for b in bridges if np.isfinite(b.cmd_age_s)) * 1e3:.0f} ms')
