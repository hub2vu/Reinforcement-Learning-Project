"""Hands one Unity message to the simulation nodes and keeps their newest drive command. No ROS.

Every node owns a Unix stream socket (unity_link/server.py); a Channel here connects to it and connects again
when the node restarts. Frames are those of unity_link/frames.py: the camera picture and the range array travel
as bytes behind a small JSON line.

    lidar.sock     <- type lidar: Unity's packed range array as it came (the node unpacks it)
    oak.sock       <- type oak: the JPEG (base64 removed here), angular velocity, linear acceleration
    joystick.sock  <- type joystick: axes, buttons, active
    vesc.sock      <- type vesc: forward speed ...   -> type command: throttle, steering for Unity
"""
import asyncio
import base64
import logging
import math
import time

from ..unity_link import frames
from .unity_fields import vehicles

LOG = logging.getLogger('clean_sim.receiver')


class Channel:
    """One connection to a node's socket, made again after it is lost."""

    def __init__(self, name, path, on_frame=None, high_water=4 * 1024 * 1024, retry_sec=1.0):
        self.name, self.path, self.on_frame = name, str(path), on_frame
        self.high_water, self.retry_sec = high_water, retry_sec
        self.writer = None
        self.reader_task = None
        self.sent = self.dropped = self.received = 0
        self.last_note = None
        self._next_attempt = 0.0

    @property
    def connected(self):
        return self.writer is not None and not self.writer.transport.is_closing()

    async def send(self, fields, blob=b''):
        if not self.connected and not await self._connect():
            return False
        try:
            frame = frames.encode(fields, blob)
        except ValueError as error:
            self.dropped += 1
            self._note(f'{self.name}: frame not sent ({error})')
            return False
        if self.writer.transport.get_write_buffer_size() > self.high_water:
            self.dropped += 1                    # the node reads slower than Unity sends: keep only fresh frames
            return False
        try:
            self.writer.write(frame)
        except (OSError, RuntimeError) as error:
            self._disconnect(str(error) or 'write failed')
            return False
        self.sent += 1
        return True

    async def _connect(self):
        now = time.monotonic()
        if now < self._next_attempt:
            return False
        self._next_attempt = now + self.retry_sec
        try:
            reader, writer = await asyncio.open_unix_connection(self.path)
        except OSError as error:
            self._note(f'{self.name} node not there ({error.strerror or error})')
            return False
        self.writer = writer
        self.last_note = None
        LOG.info('%s node connected (%s)', self.name, self.path)
        self.reader_task = asyncio.ensure_future(self._read(reader))
        return True

    async def _read(self, reader):
        try:
            while True:
                size = frames.HEADER.unpack(await reader.readexactly(frames.HEADER.size))[0]
                if size > frames.MAX_FRAME_BYTES:
                    raise ValueError('oversized frame from the node')
                body = await reader.readexactly(size)
                try:
                    fields, _ = frames.decode(body)
                except ValueError:
                    continue
                self.received += 1
                if self.on_frame is not None:
                    self.on_frame(fields)
        except asyncio.CancelledError:
            raise
        except (asyncio.IncompleteReadError, ConnectionError, OSError, ValueError) as error:
            self._disconnect(str(error) or 'connection closed')

    def _note(self, message):
        if message != self.last_note:
            LOG.info('%s', message)
            self.last_note = message

    def _disconnect(self, reason):
        writer, self.writer = self.writer, None
        if writer is not None:
            try:
                writer.close()
            except Exception:  # noqa: BLE001 - nothing more to do with a broken connection
                pass
        task, self.reader_task = self.reader_task, None
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()
        self._note(f'{self.name} node disconnected ({reason})')

    def status(self):
        return {'socket': self.path, 'connected': self.connected, 'sent': self.sent, 'dropped': self.dropped,
                'received': self.received}

    async def close(self):
        task = self.reader_task
        self._disconnect('closed')
        if task is not None:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass


class Relay:
    def __init__(self, lidar=None, oak=None, joystick=None, vesc=None, command_timeout=0.5):
        """Each argument is the socket path of that node, or None / '' to leave it out."""
        self.channels = {}
        for name, path in (('lidar', lidar), ('oak', oak), ('joystick', joystick)):
            if path:
                self.channels[name] = Channel(name, path)
        if vesc:
            self.channels['vesc'] = Channel('vesc', vesc, on_frame=self._on_command)
        self.command_timeout = command_timeout
        self.commands = {}
        self.rejected_commands = 0

    async def forward(self, data):
        now = time.monotonic()
        for vehicle in vehicles(data):
            prefix = f'V{vehicle} '
            common = {'vehicle_id': vehicle, 'received_monotonic': now}
            get = lambda name: data.get(prefix + name)  # noqa: E731
            channel = self.channels.get('lidar')
            if channel is not None and isinstance(get('LIDAR Range Array'), str):
                await channel.send({'type': 'lidar', **common, 'scan_rate_hz': get('LIDAR Scan Rate'),
                                    'angular_range': get('LIDAR Angular Range')},
                                   get('LIDAR Range Array').encode('ascii', 'replace'))
            channel = self.channels.get('oak')
            if channel is not None and (get('Front Camera Image') or get('Angular Velocity') is not None):
                try:
                    jpeg = base64.b64decode(get('Front Camera Image'), validate=True) if get('Front Camera Image') else b''
                except (TypeError, ValueError):
                    jpeg = b''
                await channel.send({'type': 'oak', **common, 'angular_velocity': get('Angular Velocity'),
                                    'linear_acceleration': get('Linear Acceleration')}, jpeg)
            channel = self.channels.get('joystick')
            if channel is not None and get('Joystick Axes') is not None:
                await channel.send({'type': 'joystick', **common, 'axes': get('Joystick Axes'),
                                    'buttons': get('Joystick Buttons'), 'active': get('Joystick Active') or '0'})
            channel = self.channels.get('vesc')
            if channel is not None and get('Linear Velocity') is not None:
                await channel.send({'type': 'vesc', **common, 'linear_velocity': get('Linear Velocity'),
                                    'encoder_ticks': get('Encoder Ticks'), 'throttle': get('Throttle'),
                                    'steering': get('Steering')})

    def _on_command(self, fields):
        try:
            if fields.get('type') != 'command':
                raise ValueError('not a command')
            vehicle = int(fields['vehicle_id'])
            values = [float(fields['throttle']), float(fields['steering'])]
            if vehicle < 1 or not all(math.isfinite(v) for v in values):
                raise ValueError('invalid command')
            self.commands[vehicle] = {'throttle': max(-1.0, min(1.0, values[0])),
                                      'steering': max(-1.0, min(1.0, values[1])),
                                      'received_monotonic': time.monotonic()}
        except (ValueError, KeyError, TypeError):
            self.rejected_commands += 1

    def command(self, vehicle, now=None):
        """The newest command for a vehicle while it is fresh, else None (Unity then gets 0 / 0)."""
        entry = self.commands.get(vehicle)
        now = time.monotonic() if now is None else now
        if entry is None or now - entry['received_monotonic'] > self.command_timeout:
            return None
        return entry

    def status(self):
        now = time.monotonic()
        return {'channels': {name: channel.status() for name, channel in self.channels.items()},
                'commands': {str(v): {'throttle': c['throttle'], 'steering': c['steering'],
                                      'age_sec': round(now - c['received_monotonic'], 3),
                                      'fresh': self.command(v, now) is not None}
                             for v, c in self.commands.items()},
                'rejected_commands': self.rejected_commands}

    async def close(self):
        for channel in self.channels.values():
            await channel.close()
