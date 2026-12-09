"""The node's end of the link to the receiver: a Unix stream socket the node owns. No ROS imports.

The node listens, the receiver connects (and connects again after either side restarts). poll() never waits,
so it is called from the node's own timer. Frames are those of frames.py.
"""
import errno
import os
import socket
import stat

from . import frames

SOCKET_DIR = '~/.cache/f1tenth-sim'      # lidar.sock, oak.sock, joystick.sock, vesc.sock


class FrameServer:
    def __init__(self, path):
        self.path = os.path.expanduser(path)
        if len(os.fsencode(self.path)) > 107:
            raise ValueError(f'socket path too long: {self.path}')
        os.makedirs(os.path.dirname(self.path), mode=0o700, exist_ok=True)
        if os.path.lexists(self.path):
            if not stat.S_ISSOCK(os.lstat(self.path).st_mode):
                raise RuntimeError(f'{self.path} exists and is not a socket')
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(self.path)
            except OSError as error:
                if error.errno not in (errno.ECONNREFUSED, errno.ENOENT):
                    raise
            else:
                raise RuntimeError(f'another node already serves {self.path}')
            finally:
                probe.close()
            os.unlink(self.path)
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(self.path)
        os.chmod(self.path, 0o600)
        self._listener.listen(1)
        self._listener.setblocking(False)
        self._client = None
        self._inbox = bytearray()

    @property
    def connected(self):
        return self._client is not None

    def _drop(self):
        if self._client is not None:
            self._client.close()
        self._client = None
        self._inbox = bytearray()

    def poll(self):
        """The frames [(fields, blob), ...] that arrived since the last call, oldest first."""
        try:
            client, _ = self._listener.accept()
            client.setblocking(False)
            self._drop()                       # a new connection replaces the old one
            self._client = client
        except (BlockingIOError, InterruptedError):
            pass
        if self._client is None:
            return []
        while True:
            try:
                chunk = self._client.recv(1 << 20)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                chunk = b''
            if not chunk:
                self._drop()
                return []
            self._inbox += chunk
        try:
            return frames.take(self._inbox)
        except ValueError:
            self._drop()
            return []

    def send(self, fields):
        """Send one frame without bytes; False when nobody is connected or the peer does not read."""
        if self._client is None:
            return False
        try:
            self._client.sendall(frames.encode(fields))
            return True
        except (BlockingIOError, InterruptedError, OSError):
            self._drop()
            return False

    def close(self):
        self._drop()
        self._listener.close()
        try:
            os.unlink(self.path)
        except OSError:
            pass


def for_vehicle(fields, vehicle_id, kind):
    """The frame's fields when it is of this kind and for this vehicle, else None. Raises on a broken frame."""
    if fields.get('type') != kind or fields.get('vehicle_id') != vehicle_id:
        return None
    received = float(fields['received_monotonic'])
    if received != received or received in (float('inf'), float('-inf')):
        raise ValueError('invalid arrival time')
    return fields
