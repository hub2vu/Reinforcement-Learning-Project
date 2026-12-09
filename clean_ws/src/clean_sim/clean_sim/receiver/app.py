"""receiver: the Socket.IO server Unity connects to ("Connect" in the simulator). Not a ROS node.

    Unity Socket.cs  <->  this process  <->  lidar.sock / oak.sock / joystick.sock / vesc.sock  <->  the nodes

It needs python-socketio 4.6.1, python-engineio 3.14.2 and aiohttp (the protocol versions of the Unity
project's SocketIOComponent). They live in clean_ws/pydeps_receiver and are put on the path for this process
only (tools/sim_up.sh receiver), so the ROS nodes never see them.

Run:  python3 -m clean_sim.receiver [--port 4567]
What a message contains and the reply is unity_fields.py; the hand-over to the nodes is relay.py.
"""
import argparse
import json
import logging
import os
import time

from aiohttp import web
import socketio

from ..unity_link.server import SOCKET_DIR
from .relay import Relay
from .unity_fields import build_reply, summarize

LOG = logging.getLogger('clean_sim.receiver')


def create_app(relay, log_interval=1.0):
    sio = socketio.AsyncServer(async_mode='aiohttp', async_handlers=False, cors_allowed_origins=[],
                               max_http_buffer_size=4 * 1024 * 1024, ping_interval=25, ping_timeout=60)
    state = {'clients': set(), 'messages': 0, 'logged_messages': 0, 'last_log': 0.0, 'summary': {}}

    @web.middleware
    async def unity_compatibility(request, handler):
        # The Unity plugin writes EIO=4 in its URL but speaks Engine.IO 3 / Socket.IO 2. Correct that one
        # query value here; the Unity files stay as they are.
        if (request.path.startswith('/socket.io/') and request.query.get('transport') == 'websocket'
                and request.query.get('EIO') == '4'):
            query = dict(request.query)
            query['EIO'] = '3'
            request = request.clone(rel_url=request.rel_url.with_query(query))
        return await handler(request)

    app = web.Application(middlewares=[unity_compatibility], client_max_size=4 * 1024 * 1024)
    sio.attach(app)

    @sio.event
    async def connect(sid, environ):
        state['clients'].add(sid)
        LOG.info('Unity connected: %s', sid)

    @sio.event
    async def disconnect(sid):
        state['clients'].discard(sid)
        LOG.info('Unity disconnected: %s', sid)

    @sio.on('Bridge')
    async def bridge(sid, data):
        if not isinstance(data, dict) or not all(isinstance(key, str) for key in data):
            LOG.warning('Bridge message ignored: not a JSON object')
            return {'ok': False}
        state['messages'] += 1
        await relay.forward(data)
        now = time.monotonic()
        if now - state['last_log'] >= log_interval:
            elapsed = now - state['last_log'] if state['last_log'] else 0.0
            rate = (state['messages'] - state['logged_messages']) / elapsed if elapsed else 0.0
            state['summary'] = summarize(data)
            status = relay.status()
            LOG.info('Unity %.1f messages/s %s | nodes %s | commands %s', rate,
                     json.dumps(state['summary'], ensure_ascii=False),
                     {name: 'connected' if ch['connected'] else 'absent' for name, ch in status['channels'].items()},
                     json.dumps(status['commands']))
            state['last_log'], state['logged_messages'] = now, state['messages']
        await sio.emit('Bridge', build_reply(data, relay.command), room=sid)
        return {'ok': True}

    async def health(request):
        # "received_frames" is read by tools/teach/teach_drive.sh and tools/drive_sim_test.sh: does Unity send?
        return web.json_response({'status': 'ready', 'unity_clients': len(state['clients']),
                                  'received_frames': state['messages'], 'latest': state['summary'],
                                  'relay': relay.status()})

    async def cleanup(application):
        await relay.close()

    app.router.add_get('/health', health)
    app.router.add_get('/', health)
    app.on_cleanup.append(cleanup)
    return app


def main():
    sockets = os.path.expanduser(SOCKET_DIR)
    parser = argparse.ArgumentParser(description='Socket.IO receiver between the Unity simulator and the simulation nodes')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=4567)
    parser.add_argument('--log-interval', type=float, default=1.0)
    parser.add_argument('--command-timeout', type=float, default=0.5,
                        help='seconds after which an old drive command is replaced by 0 / 0')
    for name in ('lidar', 'oak', 'joystick', 'vesc'):
        parser.add_argument(f'--{name}-socket', default=os.path.join(sockets, name + '.sock'),
                            help=f"socket of the {name} node; '' leaves it out")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.log_interval <= 0 or args.command_timeout <= 0:
        parser.error('port must be 1..65535; log interval and command timeout must be positive')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    for noisy in ('aiohttp.access', 'engineio.server', 'socketio.server'):   # they would print whole pictures
        logging.getLogger(noisy).setLevel(logging.WARNING)
    relay = Relay(args.lidar_socket, args.oak_socket, args.joystick_socket, args.vesc_socket, args.command_timeout)
    LOG.info('receiver on %s:%d (pid %d), nodes: %s', args.host, args.port, os.getpid(), ', '.join(relay.channels))
    web.run_app(create_app(relay, args.log_interval), host=args.host, port=args.port, print=None)
