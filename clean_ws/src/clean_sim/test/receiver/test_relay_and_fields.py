"""receiver: one Unity message reaches the nodes' sockets, and their command reaches the reply (no ROS, no Socket.IO)."""
import asyncio
import base64
import gzip

from clean_sim.receiver.relay import Relay
from clean_sim.receiver.unity_fields import build_reply, decode_scan, summarize, vehicles
from clean_sim.sim_lidar.scan_layout import decode_array
from clean_sim.unity_link.server import FrameServer, for_vehicle

JPEG = b'\xff\xd8\xff\xe0 not a real picture \n\x00\xff\xd9'
SCAN = base64.b64encode(gzip.compress('\n'.join(['1.5', 'inf', '2.25']).encode())).decode()
MESSAGE = {
    'V1 LIDAR Range Array': SCAN, 'V1 LIDAR Scan Rate': '29.87', 'V1 LIDAR Angular Range': '-180 180 0.1666667',
    'V1 Front Camera Image': base64.b64encode(JPEG).decode(), 'V1 Angular Velocity': '0 0 0.5',
    'V1 Linear Acceleration': '0.1 0 0', 'V1 Linear Velocity': '0.8 0 0', 'V1 Throttle': '0.3', 'V1 Steering': '0',
    'V1 Joystick Axes': '0 0 0', 'V1 Joystick Buttons': '0 0 0 0 0 0 0 0 1 1', 'V1 Joystick Active': '1',
    'TL1 State': '2', 'V1 Tire Frictions': '0.9 0.9 0.8 0.8',
}


def poll_until(server, count=1, tries=200):
    got = []
    for _ in range(tries):
        got += server.poll()
        if len(got) >= count:
            break
        asyncio.get_event_loop().run_until_complete(asyncio.sleep(0.005))
    return got


def test_one_message_reaches_every_node_and_the_command_comes_back(tmp_path):
    servers = {name: FrameServer(str(tmp_path / f'{name}.sock')) for name in ('lidar', 'oak', 'joystick', 'vesc')}
    relay = Relay(*(servers[name].path for name in ('lidar', 'oak', 'joystick', 'vesc')))
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(relay.forward(MESSAGE))
        for server in servers.values():
            server.poll()                                  # accept the connections
        loop.run_until_complete(relay.forward(MESSAGE))

        fields, blob = poll_until(servers['lidar'])[-1]
        assert for_vehicle(fields, 1, 'lidar') and fields['angular_range'] == '-180 180 0.1666667'
        assert list(decode_array(blob.decode('ascii'))[[0, 2]]) == [1.5, 2.25]   # Unity's packed array, untouched

        fields, blob = poll_until(servers['oak'])[-1]
        assert for_vehicle(fields, 1, 'oak') and blob == JPEG                    # the picture as bytes, no base64
        assert fields['angular_velocity'] == '0 0 0.5'

        fields, blob = poll_until(servers['joystick'])[-1]
        assert for_vehicle(fields, 1, 'joystick') and fields['active'] == '1' and blob == b''

        fields, _ = poll_until(servers['vesc'])[-1]
        assert fields['linear_velocity'] == '0.8 0 0'
        assert relay.command(1) is None
        assert servers['vesc'].send({'type': 'command', 'vehicle_id': 1, 'throttle': 0.25, 'steering': -2.0})
        loop.run_until_complete(asyncio.sleep(0.05))
        command = relay.command(1)
        assert command['throttle'] == 0.25 and command['steering'] == -1.0        # limited to -1 .. 1
        reply = build_reply(MESSAGE, relay.command)
        assert reply['V1 Throttle'] == '0.2500' and reply['V1 Steering'] == '-1.0000'
        assert relay.command(1, now=command['received_monotonic'] + 1.0) is None  # an old command is not used
        assert relay.status()['channels']['oak']['connected']
    finally:
        loop.run_until_complete(relay.close())
        loop.close()
        for server in servers.values():
            server.close()


def test_reply_without_a_command_keeps_the_car_still():
    reply = build_reply(MESSAGE)
    assert reply['V1 Throttle'] == '0' and reply['V1 Steering'] == '0' and reply['TL1 State'] == '2'
    assert reply['V1 u_FL'] == '0.9' and reply['V1 u_RR'] == '0.8'
    assert build_reply({'V2 Speed': '0'})['V2 u_FL'] == '1'
    assert vehicles({'V2 Speed': '0', 'V10 Speed': '0', 'TL1 State': '1'}) == [2, 10]


def test_summary_is_small():
    summary = summarize(MESSAGE)['1']
    assert summary['LIDAR Range Array'] == {'samples': 3, 'hits': 2, 'nearest_m': 1.5}
    assert summary['Front Camera Image']['bytes'] == len(JPEG) and summary['Front Camera Image']['jpeg']
    assert decode_scan('') == []
