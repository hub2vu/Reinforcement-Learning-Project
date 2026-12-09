"""Turn the sensor and actuator topics of one bag into plain tables (one per stream).

Every table has the measurement time `t_ns` (ROS/unix clock, nanoseconds):
  - the message header stamp when it exists and is within 1 s of the receive time,
  - otherwise the receive time `t_recv_ns` (commands have no header).
Legacy-internal topics (/hybrid_drive/*, /f1_lane/*) are not exported.
"""
import numpy as np
from sensor_msgs.msg import Imu, Joy, LaserScan
from std_msgs.msg import Float64
from vesc_msgs.msg import VescStateStamped

from bag_reader import read_messages

TOPICS = {
    '/commands/motor/duty_cycle': Float64,
    '/commands/servo/position': Float64,
    '/sensors/core': VescStateStamped,
    '/joy': Joy,
    '/oak/imu/data': Imu,
    '/scan': LaserScan,
}
SPEED_TO_ERPM_GAIN = 4614.0       # team calibration: ERPM per m/s
DEADMAN_BUTTONS = (8, 9)


def measurement_time(header, t_recv_ns):
    stamp = header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
    return stamp if stamp > 0 and abs(stamp - t_recv_ns) < 1_000_000_000 else t_recv_ns


def export(bag_dir):
    """Returns {stream name: {'columns': [...], 'rows': ndarray}} plus the 'scan' stream with arrays."""
    rows = {name: [] for name in ('duty', 'servo', 'vesc', 'joy', 'imu')}
    scan_t, scan_recv, scan_ranges, scan_meta = [], [], [], None
    joy_axes = 0
    for topic, t_recv, msg in read_messages(bag_dir, TOPICS):
        if topic == '/commands/motor/duty_cycle':
            rows['duty'].append((t_recv, t_recv, msg.data))
        elif topic == '/commands/servo/position':
            rows['servo'].append((t_recv, t_recv, msg.data))
        elif topic == '/sensors/core':
            s = msg.state
            rows['vesc'].append((measurement_time(msg.header, t_recv), t_recv, s.speed, s.speed / SPEED_TO_ERPM_GAIN,
                                 s.duty_cycle, s.current_motor, s.current_input, s.voltage_input,
                                 s.displacement, s.fault_code))
        elif topic == '/joy':
            joy_axes = max(joy_axes, len(msg.axes))
            buttons = list(msg.buttons)
            deadman = int(all(b < len(buttons) and buttons[b] for b in DEADMAN_BUTTONS))
            code = sum(1 << i for i, b in enumerate(buttons) if b)      # bit i = button i
            rows['joy'].append((measurement_time(msg.header, t_recv), t_recv, deadman, code, *msg.axes))
        elif topic == '/oak/imu/data':
            g, a = msg.angular_velocity, msg.linear_acceleration
            rows['imu'].append((measurement_time(msg.header, t_recv), t_recv, g.x, g.y, g.z, a.x, a.y, a.z))
        elif topic == '/scan':
            scan_t.append(measurement_time(msg.header, t_recv))
            scan_recv.append(t_recv)
            scan_ranges.append(np.frombuffer(msg.ranges, dtype=np.float32).copy())
            if scan_meta is None:
                scan_meta = dict(angle_min=msg.angle_min, angle_increment=msg.angle_increment,
                                 range_min=msg.range_min, range_max=msg.range_max, frame_id=msg.header.frame_id)
            scan_meta.setdefault('scan_time', []).append(msg.scan_time)

    columns = {
        'duty': ['t_ns', 't_recv_ns', 'duty'],
        'servo': ['t_ns', 't_recv_ns', 'servo'],
        'vesc': ['t_ns', 't_recv_ns', 'speed_erpm', 'speed_mps', 'duty_cycle', 'current_motor_a', 'current_input_a',
                 'voltage_v', 'displacement', 'fault_code'],
        'joy': ['t_ns', 't_recv_ns', 'deadman', 'buttons_bits'] + [f'axis{i}' for i in range(joy_axes)],
        'imu': ['t_ns', 't_recv_ns', 'gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z'],
    }
    out = {}
    for name, data in rows.items():
        width = len(columns[name])
        data = [tuple(r) + (float('nan'),) * (width - len(r)) for r in data]     # joy rows with fewer axes
        out[name] = {'columns': columns[name], 'rows': data}
    if scan_ranges:
        longest = max(len(r) for r in scan_ranges)
        ranges = np.full((len(scan_ranges), longest), np.nan, dtype=np.float32)   # NaN pads shorter scans
        counts = np.zeros(len(scan_ranges), dtype=np.int32)
        for i, r in enumerate(scan_ranges):
            ranges[i, :len(r)] = r
            counts[i] = len(r)
        scan_meta['scan_time'] = float(np.median(scan_meta['scan_time']))
        out['scan'] = {'t_ns': np.asarray(scan_t, dtype=np.int64), 't_recv_ns': np.asarray(scan_recv, dtype=np.int64),
                       'ranges': ranges, 'counts': counts, 'meta': scan_meta}
    return out
