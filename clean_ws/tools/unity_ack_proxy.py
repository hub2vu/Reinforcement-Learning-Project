#!/usr/bin/env python3
"""Pass-through between Unity and receiver.py that acknowledges Unity's data at once.

    tools/unity_ack_proxy.py <listen port> <receiver port>        (started by tools/sim_up.sh receiver)

Why it exists. Unity (Windows) reaches receiver.py (WSL) through the localhost relay that WSL provides.
That relay forwards a large message (one with a camera image) in several pieces and waits for the
acknowledgement of the first piece before it sends the rest. receiver.py's socket acknowledges late (the
normal 40 ms delayed ACK), so every message with an image arrived about 60 ms late and the Unity <-> ROS
exchange dropped from once per frame to 25 per second. Measured 2026-11-26:
docs/SIM_REAL_CALIBRATION.md.

This program sits on the port Unity connects to, acknowledges every piece immediately (TCP_QUICKACK, set
again after each read because Linux switches it off by itself) and hands the bytes to receiver.py
unchanged, without Nagle delay. No ROS, no parsing; receiver.py and system settings stay untouched.
"""
import selectors
import socket
import sys


def pair(client, receiver_port):
    upstream = socket.create_connection(('127.0.0.1', receiver_port), timeout=3.0)
    upstream.settimeout(None)
    for sock in (client, upstream):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
    return upstream


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    listen_port, receiver_port = int(sys.argv[1]), int(sys.argv[2])
    server = socket.create_server(('127.0.0.1', listen_port))
    selector = selectors.DefaultSelector()
    selector.register(server, selectors.EVENT_READ)
    other = {}                                    # socket -> the socket its bytes go to
    print(f'unity_ack_proxy: 127.0.0.1:{listen_port} -> 127.0.0.1:{receiver_port}', flush=True)

    def close(sock):
        for s in (sock, other.pop(sock, None)):
            if s is not None:
                other.pop(s, None)
                try:
                    selector.unregister(s)
                except (KeyError, ValueError):
                    pass
                s.close()

    while True:
        for key, _ in selector.select():
            sock = key.fileobj
            if sock is server:
                client, _ = server.accept()
                try:
                    upstream = pair(client, receiver_port)
                except OSError as error:
                    print(f'unity_ack_proxy: receiver.py not reachable on port {receiver_port} ({error})', flush=True)
                    client.close()
                    continue
                other[client], other[upstream] = upstream, client
                selector.register(client, selectors.EVENT_READ)
                selector.register(upstream, selectors.EVENT_READ)
                continue
            if sock not in other:
                continue                          # closed earlier in this round
            try:
                data = sock.recv(1 << 18)
                if data:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
                    other[sock].sendall(data)
            except OSError:
                data = b''
            if not data:
                close(sock)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
