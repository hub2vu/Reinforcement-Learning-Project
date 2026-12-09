"""Stop decision of vesc_bridge (docs/ARCHITECTURE.md 5.2). Pure Python, no ROS imports.

Priority (first match wins); every stop state means duty 0, servo centre, controller reset:
  1 ESTOP        latched by /estop True or the joystick estop_button. Released only by
                 /estop False (or estop_release_button) AND THEN a fresh dead-man press (rising edge).
  2 DEADMAN      require_deadman and (a dead-man button is up, /joy older than joy_timeout_sec, or the
                 dead-man has not been seen released since start-up - a restart never resumes on its own)
  3 CMD_TIMEOUT  no /ackermann_cmd for more than cmd_timeout_sec (arrival time; also before the first one)
  - RUNNING      none of the above

All times are monotonic seconds supplied by the caller.
"""
import math

INF = math.inf


class SafetyGate:
    def __init__(self, cmd_timeout_sec=0.2, joy_timeout_sec=0.25, require_deadman=True,
                 deadman_buttons=(8, 9), estop_button=-1, estop_release_button=-1):
        if not (cmd_timeout_sec > 0 and joy_timeout_sec > 0):
            raise ValueError('timeouts must be positive')
        self.deadman_buttons = tuple(int(b) for b in deadman_buttons)
        if require_deadman and (not self.deadman_buttons or min(self.deadman_buttons) < 0):
            raise ValueError('require_deadman needs at least one non-negative dead-man button index')
        self.cmd_timeout = float(cmd_timeout_sec)
        self.joy_timeout = float(joy_timeout_sec)
        self.require_deadman = bool(require_deadman)
        self.estop_button = int(estop_button)
        self.estop_release_button = int(estop_release_button)
        self.estop_latched = False
        self.estop_source = ''
        self.release_pending = False
        self._release_t = -INF
        self._cmd_t = -INF
        self._joy_t = -INF
        self._held = False            # dead-man state in the last /joy message
        self._seen_released = False   # dead-man seen up at least once since start
        self._rise_t = -INF           # last dead-man rising edge
        self.joy_too_short = False    # last /joy had fewer buttons than the dead-man needs

    # ---- inputs -----------------------------------------------------------------------------
    def on_command(self, now):
        self._cmd_t = now

    def on_joy(self, buttons, now):
        n = len(buttons)
        self.joy_too_short = bool(self.deadman_buttons) and max(self.deadman_buttons) >= n
        held = bool(self.deadman_buttons) and all(b < n and buttons[b] for b in self.deadman_buttons)
        if held and not self._held and self._seen_released:
            self._rise_t = now
        if not held:
            self._seen_released = True
        self._held = held
        self._joy_t = now
        if 0 <= self.estop_button < n and buttons[self.estop_button]:
            self.engage_estop('joystick button %d' % self.estop_button)
        elif 0 <= self.estop_release_button < n and buttons[self.estop_release_button]:
            self.request_release(now)

    def on_estop(self, engaged, now, source='/estop'):
        if engaged:
            self.engage_estop(source)
        else:
            self.request_release(now)

    def engage_estop(self, source):
        self.estop_latched = True
        self.estop_source = source
        self.release_pending = False
        self._release_t = -INF

    def request_release(self, now):
        if self.estop_latched and not self.release_pending:
            self.release_pending = True
            self._release_t = now

    # ---- decision ---------------------------------------------------------------------------
    def deadman_ok(self, now):
        if not self.require_deadman:
            return True
        return self._held and self._seen_released and (now - self._joy_t) <= self.joy_timeout

    def evaluate(self, now):
        """Returns (state, reason)."""
        deadman = self.deadman_ok(now)
        if self.estop_latched and self.release_pending:
            if not self.require_deadman or (deadman and self._rise_t > self._release_t):
                self.estop_latched = False
                self.release_pending = False
                self.estop_source = ''
        if self.estop_latched:
            if self.release_pending:
                return 'ESTOP', 'release requested: release and press the dead-man again'
            return 'ESTOP', 'E-Stop from ' + self.estop_source
        if not deadman:
            joy_age = now - self._joy_t
            if joy_age > self.joy_timeout:
                return 'DEADMAN', ('no /joy yet' if joy_age == INF else f'/joy stale {joy_age:.2f} s')
            if self.joy_too_short:
                return 'DEADMAN', f'/joy has too few buttons for dead-man {list(self.deadman_buttons)}'
            if not self._seen_released:
                return 'DEADMAN', 'release the dead-man once after start-up'
            return 'DEADMAN', f'hold dead-man buttons {list(self.deadman_buttons)}'
        cmd_age = now - self._cmd_t
        if cmd_age > self.cmd_timeout:
            return 'CMD_TIMEOUT', ('no /ackermann_cmd yet' if cmd_age == INF else f'command {cmd_age:.2f} s old')
        return 'RUNNING', ''

    def cmd_age(self, now):
        return now - self._cmd_t

    def joy_age(self, now):
        return now - self._joy_t
