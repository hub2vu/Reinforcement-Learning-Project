"""Put every stream on one time axis: one row per camera frame (the frame's capture time).

Rules (also written in README.md):
  commands (duty, servo) and dead-man   value of the last message at or before the frame time (hold)
  measurements (speed, voltage, IMU)    linear interpolation between the two neighbouring samples
  LiDAR                                 index of the scan whose stamp is nearest, plus the time difference;
                                        empty when the nearest scan is more than 100 ms away
Outside a stream's time range the cell is empty (NaN); nothing is extrapolated.
"""
import numpy as np

SCAN_MATCH_MAX_NS = 100_000_000


def hold(t, ts, values):
    index = np.searchsorted(ts, t, side='right') - 1
    out = np.where(index >= 0, np.asarray(values, dtype=float)[np.clip(index, 0, len(ts) - 1)], np.nan)
    return out


def interpolate(t, ts, values):
    return np.interp(t, ts, np.asarray(values, dtype=float), left=np.nan, right=np.nan)


def nearest(t, ts):
    right = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    left = right - 1
    index = np.where(np.abs(ts[right] - t) < np.abs(t - ts[left]), right, left)
    return index, ts[index] - t


def sample_gap(t, ts):
    """Distance between the two samples around each t [ns]; large = the stream had a pause there."""
    right = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    return ts[right] - ts[right - 1]


def build(frame_t_ns, streams):
    """streams: output of export_streams.export(). Returns (columns, 2-D float array)."""
    t = np.asarray(frame_t_ns, dtype=np.int64)
    col = lambda name, field: np.asarray([r[streams[name]['columns'].index(field)] for r in streams[name]['rows']])  # noqa: E731
    table = {}
    for name, field in (('duty', 'duty'), ('servo', 'servo'), ('joy', 'deadman')):
        if streams[name]['rows']:
            table[field] = hold(t, col(name, 't_ns'), col(name, field))
    if streams['vesc']['rows']:
        ts = col('vesc', 't_ns')
        table['speed_mps'] = interpolate(t, ts, col('vesc', 'speed_mps'))
        table['voltage_v'] = interpolate(t, ts, col('vesc', 'voltage_v'))
        table['vesc_gap_ms'] = sample_gap(t, ts) / 1e6
    if streams['imu']['rows']:
        ts = col('imu', 't_ns')
        for field in ('gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z'):
            table[field] = interpolate(t, ts, col('imu', field))
    if 'scan' in streams:
        index, diff = nearest(t, streams['scan']['t_ns'])
        matched = np.abs(diff) <= SCAN_MATCH_MAX_NS          # no scan near this frame -> leave both cells empty
        table['scan_index'] = np.where(matched, index, np.nan)
        table['scan_dt_ms'] = np.where(matched, diff / 1e6, np.nan)
    return list(table), np.column_stack([table[k] for k in table])
