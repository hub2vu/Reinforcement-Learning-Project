"""unity_link: the frame format and the node's end of the socket (no ROS)."""
import json
import socket
import struct

import pytest

from clean_sim.unity_link import frames
from clean_sim.unity_link.server import FrameServer, for_vehicle


def test_frame_with_and_without_bytes():
    plain = frames.encode({'type': 'vesc', 'n': 1})
    assert struct.unpack('!I', plain[:4])[0] == len(plain) - 4 and b'\n' not in plain
    assert frames.decode(plain[4:]) == ({'type': 'vesc', 'n': 1}, b'')
    jpeg = b'\xff\xd8 picture with a \n newline and \x00 inside'
    carried = frames.encode({'type': 'oak'}, jpeg)
    assert frames.decode(carried[4:]) == ({'type': 'oak'}, jpeg)
    assert json.loads(carried[4:].split(b'\n', 1)[0]) == {'type': 'oak'}      # the first line alone is the JSON
    with pytest.raises(ValueError):
        frames.encode({'a': 1}, b'x' * (frames.MAX_FRAME_BYTES + 1))
    with pytest.raises(ValueError):
        frames.decode(b'[1, 2]')


def test_take_keeps_an_unfinished_frame_and_drops_a_broken_one():
    data = frames.encode({'n': 1}, b'ab') + struct.pack('!I', 3) + b'{{{' + frames.encode({'n': 2})
    buffer = bytearray(data[:-3])
    assert frames.take(buffer) == [({'n': 1}, b'ab')]       # the broken frame is gone, the last one is not complete
    buffer += data[-3:]
    assert frames.take(buffer) == [({'n': 2}, b'')] and not buffer
    with pytest.raises(ValueError):
        frames.take(bytearray(struct.pack('!I', frames.MAX_FRAME_BYTES + 1)))


def test_server_frames_both_ways_and_partial_reads(tmp_path):
    server = FrameServer(str(tmp_path / 'oak.sock'))
    assert server.poll() == [] and not server.connected
    peer = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    peer.connect(server.path)
    data = frames.encode({'type': 'oak', 'vehicle_id': 1}, b'JPEG') + frames.encode({'n': 2})
    peer.sendall(data[:7])                                   # half a frame
    assert server.poll() == [] and server.connected
    peer.sendall(data[7:])
    assert server.poll() == [({'type': 'oak', 'vehicle_id': 1}, b'JPEG'), ({'n': 2}, b'')]
    assert server.send({'type': 'command', 'throttle': 0.5})
    size = struct.unpack('!I', peer.recv(4))[0]
    assert json.loads(peer.recv(size)) == {'type': 'command', 'throttle': 0.5}
    peer.close()
    assert server.poll() == [] and not server.connected
    assert not server.send({'x': 1})
    server.close()


def test_second_server_on_a_live_socket_is_refused(tmp_path):
    server = FrameServer(str(tmp_path / 'vesc.sock'))
    with pytest.raises(RuntimeError):
        FrameServer(server.path)
    server.close()
    FrameServer(server.path).close()                         # a socket file nobody serves is replaced


def test_for_vehicle_filters_kind_and_vehicle():
    fields = {'type': 'lidar', 'vehicle_id': 1, 'received_monotonic': 12.5}
    assert for_vehicle(fields, 1, 'lidar') is fields
    assert for_vehicle(fields, 2, 'lidar') is None and for_vehicle(fields, 1, 'oak') is None
    with pytest.raises(ValueError):
        for_vehicle({'type': 'lidar', 'vehicle_id': 1, 'received_monotonic': float('nan')}, 1, 'lidar')
    with pytest.raises(KeyError):
        for_vehicle({'type': 'lidar', 'vehicle_id': 1}, 1, 'lidar')
