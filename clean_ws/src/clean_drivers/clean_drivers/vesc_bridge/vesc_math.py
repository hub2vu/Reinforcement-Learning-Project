"""Speed -> duty and steering -> servo maps for vesc_bridge. Pure Python, no ROS imports.

Coefficients follow the team's 1112 controller (hybrid_drive confirmed40, confirmed.yaml and
connected_controller.py `drive()` / `feedforward()`): feed-forward + PI on the measured wheel
speed, a breakaway (launch) assist, an overspeed coast and duty rate limits. The planner-specific
parts of that controller (plan preview, sequential decel, stall fault) are not reproduced here;
the speed reference comes from /ackermann_cmd instead.

Forward only: references <= 0 stop the motor (duty 0). Negative duty is never produced.
"""
from dataclasses import dataclass
import math


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


@dataclass
class SpeedGains:
    speed_to_erpm_gain: float = 4614.0     # ERPM per m/s (confirmed.yaml speed_to_erpm_gain)
    ff_speed_mps: float = 0.08             # feedforward_speed_mps
    ff_duty: float = 0.05                  # feedforward_duty   (duty at ff_speed_mps)
    ff_slope: float = 0.025                # feedforward_slope  (duty per m/s above ff_speed_mps)
    kp: float = 0.03                       # speed_kp           (error >= 0)
    kp_overspeed: float = 0.24             # speed_overspeed_kp (error < 0)
    ki: float = 0.024                      # speed_ki
    integral_limit: float = 0.02
    duty_rise_per_sec: float = 0.2
    duty_fall_per_sec: float = 0.2         # 0 = no fall limit
    duty_limit: float = 0.09               # = vesc_config.yaml duty_cycle_max (driver clamps there too)
    breakaway_duty: float = 0.06
    breakaway_max_sec: float = 0.55
    breakaway_release_mps: float = 0.08    # breakaway_release_speed_mps
    breakaway_min_target_mps: float = 0.10  # breakaway_min_target_mps
    overspeed_coast_enable: bool = True
    overspeed_coast_error_mps: float = 0.12
    stop_reference_mps: float = 0.001      # references at or below this stop the motor at once

    def validate(self):
        positive = ('speed_to_erpm_gain', 'ff_speed_mps', 'duty_limit', 'duty_rise_per_sec', 'breakaway_max_sec')
        for name in positive:
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f'{name} must be positive, got {value}')
        for name in ('ff_duty', 'ff_slope', 'kp', 'kp_overspeed', 'ki', 'integral_limit', 'duty_fall_per_sec',
                     'breakaway_duty', 'breakaway_release_mps', 'breakaway_min_target_mps',
                     'overspeed_coast_error_mps', 'stop_reference_mps'):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f'{name} must be >= 0, got {value}')
        if self.duty_limit > 0.5:
            raise ValueError(f'duty_limit {self.duty_limit} is not a plausible RC-car limit')
        if self.breakaway_duty > self.duty_limit:
            raise ValueError('breakaway_duty must not exceed duty_limit')
        return self


class SpeedController:
    """Duty for a speed reference. step() is called at a fixed rate (vesc_bridge: 50 Hz).

    phase: STOP | BREAKAWAY | TRACK | COAST | FF_ONLY | LAUNCH_FAIL
      STOP        reference <= stop_reference_mps: duty 0 immediately, integral cleared
      BREAKAWAY   standing start: ramp (duty_rise_per_sec) up to breakaway_duty until the car moves
      TRACK       ff(v_ref) + kp*e + I, rate limited, anti-windup
      COAST       measured speed exceeds the reference by >= overspeed_coast_error_mps: duty 0
      FF_ONLY     no fresh speed feedback: ff(v_ref) + I (integral frozen, no P term)
      LAUNCH_FAIL breakaway did not move the car within breakaway_max_sec (1112: BREAKAWAY_TIMEOUT);
                  duty 0 until the reference returns to 0 or reset() (vesc_bridge resets on any stop)
    """

    def __init__(self, gains: SpeedGains):
        self.g = gains.validate()
        self.reset()

    def reset(self):
        self.duty = 0.0
        self.integral = 0.0
        self.phase = 'STOP'
        self._launch_used = False
        self._launch_t0 = None
        self._coast = False
        self._coast_confirmations = 0

    def feedforward(self, speed):
        g = self.g
        if speed <= g.ff_speed_mps:
            return g.ff_duty * max(0.0, speed) / g.ff_speed_mps
        return g.ff_duty + g.ff_slope * (speed - g.ff_speed_mps)

    def speed_from_erpm(self, erpm):
        return erpm / self.g.speed_to_erpm_gain

    def _out(self, duty, phase):
        self.duty = clamp(duty, 0.0, self.g.duty_limit)
        self.phase = phase
        return self.duty

    def step(self, v_ref, v_meas, now, dt):
        """v_ref [m/s] (already clipped by the caller), v_meas [m/s] or None when the feedback is stale,
        now: monotonic seconds, dt: seconds since the previous step. Returns duty in [0, duty_limit]."""
        g = self.g
        dt = clamp(dt, 0.0, 0.1)
        if not math.isfinite(v_ref) or v_ref <= g.stop_reference_mps:
            self.integral = 0.0
            self._launch_used = False          # the next start may use the breakaway again
            self._launch_t0 = None
            self._coast, self._coast_confirmations = False, 0
            return self._out(0.0, 'STOP')
        if self.phase == 'LAUNCH_FAIL':
            return self._out(0.0, 'LAUNCH_FAIL')
        prev = self.duty
        ff = self.feedforward(v_ref)
        upper = min(g.duty_limit, prev + g.duty_rise_per_sec * dt)
        lower = max(0.0, prev - g.duty_fall_per_sec * dt) if g.duty_fall_per_sec > 0 else 0.0
        v = None if v_meas is None or not math.isfinite(v_meas) else max(0.0, v_meas)

        # 1) breakaway assist for a standing start (needs a fresh speed to know the car is standing)
        if (not self._launch_used and v is not None and v < g.breakaway_release_mps and
                v_ref >= g.breakaway_min_target_mps):
            self._launch_used, self._launch_t0, self.phase = True, now, 'BREAKAWAY'
        if self.phase == 'BREAKAWAY':
            if v is not None and v >= g.breakaway_release_mps:
                # moving: hand over to PI, integral matched to the current output (1112 handoff)
                matched = prev - ff - g.kp * (v_ref - v)
                self.integral = clamp(max(self.integral, matched), -g.integral_limit, g.integral_limit)
                self.phase = 'TRACK'
            elif now - self._launch_t0 >= g.breakaway_max_sec:
                if v is not None:
                    self.integral = 0.0
                    return self._out(0.0, 'LAUNCH_FAIL')
                self.phase = 'TRACK'           # cannot tell without feedback: continue on feed-forward
            else:
                return self._out(min(g.breakaway_duty, prev + g.duty_rise_per_sec * dt), 'BREAKAWAY')

        # 2) no fresh feedback: feed-forward + frozen integral
        if v is None:
            return self._out(clamp(ff + self.integral, lower, upper), 'FF_ONLY')

        error = v_ref - v
        # 3) overspeed coast (1112 overspeed_coast_*)
        if g.overspeed_coast_enable:
            if error <= -g.overspeed_coast_error_mps:
                self._coast, self._coast_confirmations = True, 0
            elif self._coast:
                self._coast_confirmations += 1
                if error >= -(g.overspeed_coast_error_mps - 0.01) or self._coast_confirmations >= 2:
                    self._coast, self._coast_confirmations = False, 0
            if self._coast:
                self.integral = min(0.0, self.integral)
                return self._out(0.0, 'COAST')

        # 4) PI with rate limits and anti-windup (integral kept only if it does not push into a limit)
        trial = clamp(self.integral + g.ki * error * dt, -g.integral_limit, g.integral_limit)
        kp = g.kp_overspeed if error < 0 else g.kp
        raw = ff + kp * error + trial
        duty = clamp(raw, lower, upper)
        if abs(raw - duty) < 1e-9 or (raw > duty and error < 0) or (raw < duty and error > 0):
            self.integral = trial
        return self._out(duty, 'TRACK')


@dataclass
class ServoMap:
    """Steering angle [rad, + = left] -> VESC servo position (1112 V14.7 calibration)."""
    center: float = 0.455
    full_left: float = 0.0
    full_right: float = 0.94
    max_steer_rad: float = math.radians(28.615)

    def validate(self):
        for name in ('center', 'full_left', 'full_right'):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                raise ValueError(f'servo {name} must be in [0, 1], got {value}')
        if not (math.isfinite(self.max_steer_rad) and 0.0 < self.max_steer_rad < math.radians(60.0)):
            raise ValueError(f'max_steer_rad {self.max_steer_rad} is not plausible')
        if self.full_left == self.center or self.full_right == self.center:
            raise ValueError('servo end points must differ from the centre')
        return self

    def servo(self, steer_rad):
        if not math.isfinite(steer_rad):
            return self.center
        s = clamp(steer_rad / self.max_steer_rad, -1.0, 1.0)
        if s >= 0.0:
            return self.center + (self.full_left - self.center) * s
        return self.center + (self.center - self.full_right) * s

    def steer(self, servo):
        """Inverse map (used by tests and to read /sensors/servo_position_command)."""
        if (servo - self.center) * (self.full_left - self.center) >= 0.0:
            s = (servo - self.center) / (self.full_left - self.center)
        else:
            s = (servo - self.center) / (self.center - self.full_right)
        return clamp(s, -1.0, 1.0) * self.max_steer_rad
