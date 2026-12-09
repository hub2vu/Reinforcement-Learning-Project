"""The frame format between the receiver and the simulation nodes. No ROS, no sockets: bytes in, bytes out.

One frame on a Unix stream socket:

    4 bytes   length of what follows (big-endian)
    one line  JSON object with the small fields (no newline inside)
    b'\\n'     only when bytes follow
    bytes     the large part as it is: a JPEG, or Unity's packed range array

The large part never goes through JSON: a camera picture is hundreds of kilobytes thirty times a second, and
as a JSON string it would be escaped, copied and parsed on both sides for nothing.
"""
import json
import struct

HEADER = struct.Struct('!I')
MAX_FRAME_BYTES = 8 * 1024 * 1024


def encode(fields, blob=b''):
    """One frame, ready to write. fields: a dict of JSON values; blob: bytes carried as they are."""
    line = json.dumps(fields, allow_nan=False, separators=(',', ':')).encode()
    body = line + b'\n' + blob if blob else line
    if len(body) > MAX_FRAME_BYTES:
        raise ValueError(f'frame of {len(body)} bytes exceeds {MAX_FRAME_BYTES}')
    return HEADER.pack(len(body)) + body


def decode(body):
    """(fields, blob) of one frame body (what follows the 4 length bytes)."""
    line, separator, blob = bytes(body).partition(b'\n')
    fields = json.loads(line)
    if not isinstance(fields, dict):
        raise ValueError('a frame starts with a JSON object')
    return fields, blob if separator else b''


def take(buffer):
    """Remove the complete frames from the front of a bytearray; returns [(fields, blob), ...].

    A frame that cannot be read is dropped; a length above the limit raises ValueError (the stream is lost).
    """
    frames = []
    while len(buffer) >= HEADER.size:
        size = HEADER.unpack_from(buffer)[0]
        if size > MAX_FRAME_BYTES:
            raise ValueError('oversized frame')
        if len(buffer) < HEADER.size + size:
            break
        body = bytes(buffer[HEADER.size:HEADER.size + size])
        del buffer[:HEADER.size + size]
        try:
            frames.append(decode(body))
        except ValueError:
            pass
    return frames
