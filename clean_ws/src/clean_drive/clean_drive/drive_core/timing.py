"""How long the ticks take and how regularly the commands go out (no ROS).

A window is the ticks between two state messages; the counters run since the node started.
"""
import statistics


class Timing:
    def __init__(self, period_s):
        self.period_ms = float(period_s) * 1e3
        self.ticks = 0
        self.late_ticks = 0
        self._last_sent = None
        self._tick_ms, self._period_ms, self._parts = [], [], []

    def sent(self, sent_mono, tick_ms, decision=None):
        """Call once per tick, after the command went out."""
        self.ticks += 1
        if self._last_sent is not None:
            period = (sent_mono - self._last_sent) * 1e3
            self._period_ms.append(period)
            if period > 1.5 * self.period_ms:
                self.late_ticks += 1
        self._last_sent = sent_mono
        self._tick_ms.append(tick_ms)
        if decision is not None:
            self._parts.append((decision.picture_ms, decision.policy_ms, decision.guard_ms))

    def interrupted(self):
        """The node did something long on purpose between two ticks (saving the record while the car is held):
        the next command's distance to the last one is not counted."""
        self._last_sent = None

    def window(self):
        """Medians and maxima of the ticks since the last call (NaN where there was nothing), then start again."""
        nan = float('nan')
        out = {'tick_ms_median': statistics.median(self._tick_ms) if self._tick_ms else nan,
               'tick_ms_max': max(self._tick_ms) if self._tick_ms else nan,
               'period_ms_max': max(self._period_ms) if self._period_ms else nan}
        for index, name in enumerate(('picture_ms', 'policy_ms', 'guard_ms')):
            out[name] = statistics.median(part[index] for part in self._parts) if self._parts else nan
        self._tick_ms, self._period_ms, self._parts = [], [], []
        return out
