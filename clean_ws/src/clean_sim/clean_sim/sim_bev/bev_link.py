"""The pictures Unity's SimBevCamera.cs sends, taken out of the byte stream (no ROS in this file).

Unity connects to 127.0.0.1:<port> and sends for every picture 4 bytes (its length, big-endian) and then the JPG.
"""
import struct

from ..unity_port import UnityPort

LENGTH = struct.Struct('!I')
LARGEST = 4 * 1024 * 1024        # [bytes] a longer picture cannot be: the stream is out of step
JPG_START = b'\xff\xd8'


class BevLink:
    """Waits for Unity on a local port and hands out the newest picture that has arrived."""

    def __init__(self, port):
        self.unity = UnityPort(port)
        self.connection = 0          # the connection that `rest` came from
        self.rest = bytearray()
        self.pictures = 0            # whole pictures received so far
        self.out_of_step = 0         # how often the stream could not be read and the connection was closed

    @property
    def connected(self):
        return self.unity.connected

    def poll(self):
        """The newest whole picture received since the last call (JPG bytes), or None. Older ones are skipped."""
        data = self.unity.read()
        if self.unity.connections != self.connection:
            self.connection, self.rest = self.unity.connections, bytearray()
        self.rest += data
        newest = None
        while len(self.rest) >= LENGTH.size + len(JPG_START):
            size = LENGTH.unpack_from(self.rest)[0]
            start = self.rest[LENGTH.size:LENGTH.size + len(JPG_START)]
            if size > LARGEST or start != JPG_START:      # not the beginning of a picture: start again with a new connection
                self.out_of_step += 1
                self.unity.drop()
                self.rest = bytearray()
                break
            if len(self.rest) < LENGTH.size + size:
                break
            newest = bytes(self.rest[LENGTH.size:LENGTH.size + size])
            del self.rest[:LENGTH.size + size]
            self.pictures += 1
        return newest

    def close(self):
        self.unity.close()
