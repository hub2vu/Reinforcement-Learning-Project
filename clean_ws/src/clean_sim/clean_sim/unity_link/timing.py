"""Give simulated messages the timing of the real sensors. No ROS imports.

The real drivers stamp a message when the sensor measured and deliver it some milliseconds later (LiDAR 33.7 ms,
camera 64.5 ms on the car). A node here stamps with the estimated Unity capture time and hands the publish call
to a DelayLine, which runs it at capture + latency.
"""
import heapq
import json
import math
import threading
import time


class DelayLine:
    """Runs callables at given time.monotonic() instants from one background thread."""

    def __init__(self, name='delay-line'):
        self._heap = []
        self._wake = threading.Condition()
        self._count = 0
        self._stop = False
        self.errors = 0
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def at(self, when, call):
        with self._wake:
            heapq.heappush(self._heap, (float(when), self._count, call))
            self._count += 1
            self._wake.notify()

    def _run(self):
        while True:
            with self._wake:
                while not self._stop:
                    if self._heap:
                        wait = self._heap[0][0] - time.monotonic()
                        if wait <= 0:
                            break
                        self._wake.wait(wait)
                    else:
                        self._wake.wait()
                if self._stop:
                    return
                _, _, call = heapq.heappop(self._heap)
            try:
                call()
            except Exception:  # noqa: BLE001 - a publish that fails during shutdown must not stop the line
                self.errors += 1

    def close(self):
        with self._wake:
            self._stop = True
            self._wake.notify()
        self._thread.join(timeout=1.0)


def load_intervals(path, topic):
    """The publish intervals of one topic as recorded on the car: {"topics": {topic: {"intervals_sec": [...]}}}."""
    with open(path, encoding='utf-8') as handle:
        data = json.load(handle)
    try:
        intervals = [float(v) for v in data['topics'][topic]['intervals_sec']]
    except (KeyError, TypeError, ValueError):
        raise ValueError(f'{path} has no intervals for {topic}') from None
    if not intervals or not all(math.isfinite(v) and v > 0 for v in intervals):
        raise ValueError('intervals must be positive and finite')
    return intervals


def stamp_ns(now_ns, mono, last_ns=0):
    """ROS time (ns) of a time.monotonic() instant, strictly after the stamp given before.

    now_ns: the ROS clock now.  mono: the instant.  last_ns: the previous stamp of this stream.
    """
    return max(now_ns - int(round((time.monotonic() - float(mono)) * 1e9)), last_ns + 1000)
