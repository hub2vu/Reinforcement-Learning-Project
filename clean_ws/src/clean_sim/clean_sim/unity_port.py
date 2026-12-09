"""A local port that Unity connects to and sends on. Shared by sim_truth and sim_bev (no ROS in this file).

Unity (Windows) reaches the port through the localhost relay of WSL. That relay sends a large message in pieces and
waits for the acknowledgement of the first piece before it sends the rest, so every read is acknowledged at once
(TCP_QUICKACK, set again after each read because Linux switches it off by itself; measured for the front camera,
see tools/unity_ack_proxy.py).
"""
import socket


class UnityPort:
    def __init__(self, port):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(('127.0.0.1', port))
        self.server.listen(1)
        self.server.setblocking(False)
        self.client = None
        self.connections = 0          # how often Unity has connected: after a new connection, what was left of the old one is rubbish

    @property
    def connected(self):
        return self.client is not None

    def read(self):
        """The bytes that have arrived since the last call (b'' if nothing came)."""
        if self.client is None:
            try:
                self.client, _ = self.server.accept()
            except BlockingIOError:
                return b''
            self.client.setblocking(False)
            self.connections += 1
        parts = []
        while True:
            try:
                data = self.client.recv(1 << 18)
                if data:
                    self.client.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
            except BlockingIOError:
                break
            except OSError:
                data = b''
            if not data:                    # Unity closed the connection (Play stopped): wait for the next one
                self.drop()
                break
            parts.append(data)
        return b''.join(parts)

    def drop(self):
        """Close the connection to Unity; Unity connects again by itself."""
        if self.client is not None:
            self.client.close()
            self.client = None

    def close(self):
        self.drop()
        self.server.close()
