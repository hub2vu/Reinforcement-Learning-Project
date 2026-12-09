"""What Unity's Socket.cs sends in one "Bridge" message and what it wants back. No sockets, no ROS.

A message is a flat JSON object of strings. The fields of vehicle N start with "VN " (for example
"V1 LIDAR Range Array"). Unity sends the next message only after it got a reply to this one.
"""
import base64
import gzip
import hashlib
import io
import math
import re

VEHICLE_KEY = re.compile(r'^V([1-9][0-9]*) ')
MAX_SCAN_BYTES = 4 * 1024 * 1024


def vehicles(data):
    return sorted({int(m.group(1)) for key in data if (m := VEHICLE_KEY.match(key))})


def decode_scan(encoded):
    """Unity DataCompressor: string[] -> text, one value per line -> gzip -> base64."""
    if not isinstance(encoded, str) or not encoded:
        return []
    with gzip.GzipFile(fileobj=io.BytesIO(base64.b64decode(encoded, validate=True))) as stream:
        raw = stream.read(MAX_SCAN_BYTES + 1)
    if len(raw) > MAX_SCAN_BYTES:
        raise ValueError('decoded LiDAR array exceeds 4 MiB')
    return [float(value) for value in raw.decode('utf-8').split()]


def summarize(data):
    """A small picture of one message for the log (once a second, never per message): no images, no full scans."""
    out = {}
    for number in vehicles(data):
        prefix = f'V{number} '
        state = {}
        for field in ('Speed', 'Throttle', 'Steering', 'Angular Velocity', 'Linear Velocity', 'LIDAR Scan Rate',
                      'LIDAR Angular Range', 'Joystick Active'):
            if prefix + field in data:
                state[field] = data[prefix + field]
        if prefix + 'LIDAR Range Array' in data:
            try:
                values = decode_scan(data[prefix + 'LIDAR Range Array'])
                hits = [v for v in values if math.isfinite(v) and v > 0]
                state['LIDAR Range Array'] = {'samples': len(values), 'hits': len(hits),
                                              'nearest_m': min(hits) if hits else None}
            except (ValueError, OSError, EOFError, UnicodeError) as error:
                state['LIDAR Range Array'] = {'decode_error': str(error)}
        if prefix + 'Front Camera Image' in data:
            try:
                image = base64.b64decode(data[prefix + 'Front Camera Image'], validate=True)
                state['Front Camera Image'] = {'bytes': len(image), 'jpeg': image.startswith(b'\xff\xd8'),
                                               'sha256_12': hashlib.sha256(image).hexdigest()[:12]}
            except (TypeError, ValueError) as error:
                state['Front Camera Image'] = {'decode_error': str(error)}
        out[str(number)] = state
    return out


def build_reply(data, command=None):
    """The answer to one message. command(vehicle) gives {'throttle', 'steering'} or None.

    Values are strings because Socket.cs reads them as strings. Without a fresh command a vehicle gets
    throttle 0 and steering 0, so a car in autonomous mode stands still.
    """
    reply = {key: value for key, value in data.items() if re.fullmatch(r'TL[1-9][0-9]* State', key)}
    reply.update({'Auto Time': 'false', 'Time Scale': '1', 'Time': '12', 'Weather': '1', 'Clouds': '0',
                  'Fog': '0', 'Rain': '0', 'Snow': '0'})
    for number in vehicles(data):
        prefix = f'V{number} '
        wanted = command(number) if command else None
        fields = {'Reset': 'False', 'CoSim': '0',
                  'Throttle': f"{wanted['throttle']:.4f}" if wanted else '0',
                  'Steering': f"{wanted['steering']:.4f}" if wanted else '0',
                  'Brake': '0', 'Handbrake': '0', 'Linear Velocity': '0', 'Angular Velocity': '0',
                  'Headlights': '0', 'Indicators': '0'}
        try:
            friction = [float(part) for part in str(data.get(prefix + 'Tire Frictions', '')).split()]
        except ValueError:
            friction = []
        for i, wheel in enumerate(('FL', 'FR', 'RL', 'RR')):
            fields['u_' + wheel] = str(friction[i]) if i < len(friction) else '1'
        reply.update({prefix + key: value for key, value in fields.items()})
    return reply
