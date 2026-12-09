"""The QoS every sensor topic had in the recordings of the car: reliable, volatile, keep last 10.

The simulated sensor nodes publish with it, so a subscriber sees the same offer as on the car
(the clean nodes subscribe best-effort with a queue of one, which matches both).
"""
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy


def recorded_qos():
    return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.VOLATILE)
