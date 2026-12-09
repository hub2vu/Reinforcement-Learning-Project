"""Does the policy use the yaw rate as feedback? K_omega = d(steering command) / d(yaw rate).

The steering command is the normalized one (-1..1, left positive); the yaw rate is in rad/s, left positive. With
everything else the policy sees held as it is, the yaw rate it is given is moved up and down by `delta` and the
change of the mean action is divided by the change of the yaw rate:

    K_omega = (steer(yaw_rate + delta) - steer(yaw_rate - delta)) / (2 * delta)      [1 / (rad/s)]

Negative: the car is told it turns left faster than before, and the policy steers further right, i.e. it works
against a rotation it did not ask for (damping). Zero: the input is ignored. The stop rule of a stage in
train_rlpd.py --stage2 uses the mean over the states its check drives pass through.
"""

DELTA = 0.2


def yaw_rate_gain(policy, inputs, hidden=None, delta=DELTA):
    """One control step with the probe. inputs: fpv_img, lidar, current_speed, yaw_rate, prev_action for one
    frame, batch 1.

    Returns (action [1, 2], hidden, K_omega): the action and recurrent state are those of the unchanged yaw rate.
    """
    fpv, lidar, speed, yaw, prev = (x.expand(3, *x.shape[1:]) for x in inputs)
    yaw = yaw + yaw.new_tensor([0.0, delta, -delta]).reshape(3, *([1] * (yaw.ndim - 1)))
    # a GRU keeps its state as [layers, batch, hidden]; the frame stack as [batch, frames, features]
    batch_axis = 1 if policy.architecture["temporal_mode"] == "gru" else 0
    if hidden is not None:
        shape = list(hidden.shape)
        shape[batch_axis] = 3
        hidden = hidden.expand(*shape).contiguous()
    action, state = policy(fpv, lidar, speed, yaw, prev, hidden=hidden, deterministic=True)
    gain = float((action[1, 0] - action[2, 0]) / (2 * delta))
    return action[:1], state.narrow(batch_axis, 0, 1).contiguous(), gain
