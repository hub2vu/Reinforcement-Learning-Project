"""Read rosbag2 sqlite3 files without touching them (opened read-only + immutable).

    for topic, t_recv_ns, msg in read_messages(bag_dir, {'/scan': LaserScan}):
        ...

A bag directory may hold several .db3 files (rosbag_0.db3, rosbag_1.db3, ...); they are read in name order.
t_recv_ns is the time the recorder received the message (ROS/unix clock, nanoseconds).
"""
import glob
import os
import sqlite3
import urllib.parse

from rclpy.serialization import deserialize_message


def db_files(bag_dir):
    files = sorted(glob.glob(os.path.join(bag_dir, '*.db3')))
    if not files:
        raise FileNotFoundError(f'no .db3 in {bag_dir}')
    return files


def _connect(path):
    return sqlite3.connect('file:' + urllib.parse.quote(path) + '?mode=ro&immutable=1', uri=True)


def topic_counts(bag_dir):
    """{topic: (type name, message count)} summed over all files of the bag."""
    out = {}
    for path in db_files(bag_dir):
        con = _connect(path)
        try:
            rows = con.execute('SELECT t.name, t.type, COUNT(m.id) FROM topics t '
                               'LEFT JOIN messages m ON m.topic_id = t.id GROUP BY t.id').fetchall()
        finally:
            con.close()
        for name, type_name, count in rows:
            out[name] = (type_name, out.get(name, (type_name, 0))[1] + count)
    return out


def read_messages(bag_dir, wanted):
    """Yield (topic, t_recv_ns, message) for the topics in `wanted` ({topic: message class}), in time order."""
    marks = ','.join('?' * len(wanted))
    for path in db_files(bag_dir):
        con = _connect(path)
        try:
            cursor = con.execute(
                'SELECT t.name, m.timestamp, m.data FROM messages m JOIN topics t ON m.topic_id = t.id '
                f'WHERE t.name IN ({marks}) ORDER BY m.timestamp', list(wanted))
            for name, stamp, data in cursor:
                yield name, int(stamp), deserialize_message(bytes(data), wanted[name])
        finally:
            con.close()
