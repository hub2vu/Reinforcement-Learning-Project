"""Pushes: now and then the car is sent a little beside the line on purpose (no ROS in this file).

A model that has only seen perfect driving does not know what to do once it is a few centimetres off the line.
So during a teaching drive the car is, from time to time, steered along a line that swings out to one side and
comes back. The teacher's own decision stays clean and is what the model learns: wherever the car is, the
decision is the right answer from there ("10 cm left of the line -> steer right").

A push is half a sine wave of sideways distance: out, peak, back, within `length` seconds. Between cones there is
none (the gap there is only a few centimetres), and in corners and in the cone corridor it is smaller.
(Adding a bump to the steering instead does not work: the teacher corrects it at once and the car hardly moves
off the line - tried on 2026-11-28 with up to 14 degrees: 95 % of the samples stayed within 5 cm.)
"""
import math
import random
from dataclasses import dataclass

from .route import CONES, CORRIDOR, LANE, SHARP_TURN, TUNNEL

# how much of `peak_cm` a push may use in each stretch of the course
# (cone corridor: the body passes the cones at 6-7 cm at best, so a push of 12 cm may take 2.4 cm of that)
STRENGTH = {LANE: 1.0, SHARP_TURN: 0.4, TUNNEL: 0.4, CORRIDOR: 0.2, CONES: 0.0}


@dataclass
class PushSettings:
    peak_cm: float = 0.0         # [cm] furthest a push takes the car from the line; 0 = never push
    seed: int = 0                # same seed = same pushes at the same times
    pause_min_s: float = 2.0     # quiet time between two pushes
    pause_max_s: float = 5.0
    length_min_s: float = 2.0    # how long one push lasts (out and back)
    length_max_s: float = 4.0
    min_speed: float = 0.25      # [m/s] no push while the car is slower (standing, stopping)


class Pushes:
    def __init__(self, settings=None):
        self.st = settings or PushSettings()
        self.rng = random.Random(self.st.seed)
        self.begin = None        # when the next push begins (or the running one began)
        self.peak = 0.0          # [m] peak of the running push, left positive; 0 = none running
        self.length = 0.0

    def sideways(self, now, zone, speed):
        """How far left of the line [m] the car is to be sent at time `now` [s]."""
        st = self.st
        if st.peak_cm <= 0.0:
            return 0.0
        if self.begin is None:
            self.begin = now + self.rng.uniform(st.pause_min_s, st.pause_max_s)
        limit = 0.01 * st.peak_cm * STRENGTH.get(int(zone), 0.0)
        if now < self.begin:
            return 0.0
        if self.peak == 0.0:                                    # a push is due
            if limit == 0.0 or abs(speed) < st.min_speed:       # not here: look again in half a second
                self.begin = now + 0.5
                return 0.0
            side = 1.0 if self.rng.random() < 0.5 else -1.0
            self.peak = side * limit * self.rng.uniform(0.5, 1.0)
            self.length = self.rng.uniform(st.length_min_s, st.length_max_s)
            self.begin = now
        part = (now - self.begin) / self.length
        if part >= 1.0 or limit == 0.0:                         # over, or the car has reached the cones
            self.peak = 0.0
            self.begin = now + self.rng.uniform(st.pause_min_s, st.pause_max_s)
            return 0.0
        return max(-limit, min(limit, self.peak * math.sin(math.pi * part)))   # a tighter stretch than where it began: its limit
