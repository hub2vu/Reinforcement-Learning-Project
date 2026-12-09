"""sim_bev.bev_link: Unity's byte stream -> whole JPG pictures (no ROS)."""
import socket
import struct

from clean_sim.sim_bev.bev_link import BevLink

FIRST = b'\xff\xd8' + b'first picture' + b'\xff\xd9'
SECOND = b'\xff\xd8' + b'second picture, a little longer' + b'\xff\xd9'


def packed(picture):
    return struct.pack('!I', len(picture)) + picture


def poll_until(link, wanted):
    got = None
    for _ in range(500):
        got = link.poll() or got
        if wanted(got):
            break
    return got


def connect(link):
    return socket.create_connection(('127.0.0.1', link.unity.server.getsockname()[1]))


def test_whole_pictures_come_out_and_the_newest_wins():
    link = BevLink(0)                                      # any free port
    assert link.poll() is None
    unity = connect(link)
    unity.sendall(packed(FIRST) + packed(SECOND)[:10])     # one whole picture and the beginning of the next
    assert poll_until(link, lambda p: p is not None) == FIRST
    assert link.poll() is None                             # the second one is not complete yet
    unity.sendall(packed(SECOND)[10:] + packed(FIRST) + packed(SECOND))
    assert poll_until(link, lambda p: link.pictures == 4) == SECOND      # three arrived, the newest is handed out
    assert link.out_of_step == 0
    unity.close()
    link.close()


def test_a_stream_out_of_step_starts_again_with_the_next_connection():
    link = BevLink(0)
    unity = connect(link)
    unity.sendall(packed(FIRST)[3:])                       # begins in the middle of a picture
    poll_until(link, lambda p: link.out_of_step == 1)
    assert link.out_of_step == 1 and not link.connected and link.pictures == 0
    unity.close()
    again = connect(link)
    again.sendall(packed(SECOND))
    assert poll_until(link, lambda p: p is not None) == SECOND
    again.close()
    link.close()


def test_half_a_picture_of_a_lost_connection_is_forgotten():
    link = BevLink(0)
    unity = connect(link)
    unity.sendall(packed(FIRST)[:12])
    poll_until(link, lambda p: len(link.rest) == 12)
    unity.close()
    poll_until(link, lambda p: not link.connected)
    again = connect(link)
    again.sendall(packed(SECOND))
    assert poll_until(link, lambda p: p is not None) == SECOND and link.out_of_step == 0
    again.close()
    link.close()
