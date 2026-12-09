"""VESC commands -> the two numbers Unity takes. No ROS imports. No vehicle model here:
how the car reacts to a duty is decided inside Unity (VehicleController.cs, "Real car model").

  throttle = duty / duty_limit                     in [-1, 1]
  steering = (servo_center - servo) / span         in [-1, 1], + = left
             span = centre - full_left for left turns, full_right - centre for right turns
A duty older than command_timeout_sec counts as 0 (the VESC firmware does the same on the car).
"""
from dataclasses import dataclass


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


@dataclass
class CommandMap:
    duty_limit: float = 0.09            # = vesc_driver duty_cycle_max = Unity RealDutyLimit
    servo_min: float = 0.0              # vesc_driver servo_min
    servo_max: float = 0.95             # vesc_driver servo_max
    servo_center: float = 0.455
    servo_full_left: float = 0.0
    servo_full_right: float = 0.94
    command_timeout_sec: float = 1.0

    def __post_init__(self):
        self.duty = 0.0
        self.duty_time = None
        self.servo = self.servo_center

    def set_duty(self, duty, now):
        self.duty = clamp(float(duty), -self.duty_limit, self.duty_limit)
        self.duty_time = now

    def set_servo(self, servo):
        self.servo = clamp(float(servo), self.servo_min, self.servo_max)

    def applied_duty(self, now):
        if self.duty_time is None or now - self.duty_time > self.command_timeout_sec:
            return 0.0
        return self.duty

    def throttle(self, now):
        return clamp(self.applied_duty(now) / self.duty_limit, -1.0, 1.0)

    def steering(self):
        offset = self.servo_center - self.servo
        span = (self.servo_center - self.servo_full_left) if offset >= 0.0 else (self.servo_full_right - self.servo_center)
        return clamp(offset / span, -1.0, 1.0)
