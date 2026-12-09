"""safety.SafetyGate: stop priority, timeouts, E-Stop latch and release (no ROS)."""
import pytest

from clean_drivers.vesc_bridge.safety import SafetyGate

UP = [0] * 24
HELD = [0] * 8 + [1, 1] + [0] * 14
ONE = [0] * 8 + [1, 0] + [0] * 14


def armed_gate(t=0.0, **kw):
    """Gate with the dead-man released once and then held, plus a fresh command."""
    g = SafetyGate(**kw)
    g.on_joy(UP, t)
    g.on_joy(HELD, t + 0.02)
    g.on_command(t + 0.02)
    return g


def test_startup_needs_joy_release_then_press_then_command():
    g = SafetyGate()
    assert g.evaluate(0.0) == ('DEADMAN', 'no /joy yet')
    g.on_joy(HELD, 0.10)                          # held while starting: not accepted
    assert g.evaluate(0.10)[0] == 'DEADMAN'
    assert 'release the dead-man' in g.evaluate(0.10)[1]
    g.on_joy(UP, 0.12)
    g.on_joy(HELD, 0.14)
    assert g.evaluate(0.14) == ('CMD_TIMEOUT', 'no /ackermann_cmd yet')
    g.on_command(0.15)
    assert g.evaluate(0.16) == ('RUNNING', '')


def test_command_timeout_is_0_2_s_after_arrival():
    g = armed_gate()
    for k in range(1, 9):                         # keep /joy fresh
        g.on_joy(HELD, 0.02 + 0.02 * k)
    assert g.evaluate(0.21)[0] == 'RUNNING'       # 0.19 s old
    assert g.evaluate(0.23)[0] == 'CMD_TIMEOUT'   # 0.21 s old
    g.on_command(0.23)
    assert g.evaluate(0.24)[0] == 'RUNNING'


def test_joy_timeout_and_button_release():
    g = armed_gate()
    g.on_command(0.25)
    assert g.evaluate(0.265)[0] == 'RUNNING'      # /joy 0.245 s old
    assert g.evaluate(0.275)[0] == 'DEADMAN'      # /joy 0.255 s old
    g.on_joy(HELD, 0.30)
    assert g.evaluate(0.30)[0] == 'RUNNING'
    g.on_joy(ONE, 0.32)                           # one button up
    assert g.evaluate(0.32)[0] == 'DEADMAN'


def test_estop_has_priority_and_needs_release_plus_new_press():
    g = armed_gate()
    g.on_estop(True, 0.05)
    assert g.evaluate(0.05)[0] == 'ESTOP'
    g.on_estop(False, 0.06)                       # release request alone is not enough
    g.on_joy(HELD, 0.07)
    g.on_command(0.07)
    state, reason = g.evaluate(0.07)
    assert state == 'ESTOP' and 'release requested' in reason and g.release_pending
    g.on_joy(UP, 0.08)
    g.on_joy(HELD, 0.09)                          # fresh press after the request
    g.on_command(0.09)
    assert g.evaluate(0.09)[0] == 'RUNNING' and not g.estop_latched


def test_press_before_release_request_does_not_count():
    g = armed_gate()
    g.on_estop(True, 0.05)
    g.on_joy(UP, 0.06)
    g.on_joy(HELD, 0.07)                          # pressed BEFORE the release request
    g.on_estop(False, 0.08)
    g.on_command(0.08)
    assert g.evaluate(0.09)[0] == 'ESTOP'


def test_new_estop_cancels_pending_release():
    g = armed_gate()
    g.on_estop(True, 0.05)
    g.on_estop(False, 0.06)
    g.on_estop(True, 0.07)                        # keyboard re-publishes True
    g.on_joy(UP, 0.08)
    g.on_joy(HELD, 0.09)
    g.on_command(0.09)
    assert g.evaluate(0.09)[0] == 'ESTOP' and not g.release_pending


def test_joystick_estop_buttons():
    g = armed_gate(estop_button=3, estop_release_button=2)
    pressed = list(HELD)
    pressed[3] = 1
    g.on_joy(pressed, 0.05)
    assert g.evaluate(0.05)[0] == 'ESTOP'
    release = list(UP)
    release[2] = 1
    g.on_joy(release, 0.06)                       # release button (dead-man up)
    g.on_joy(HELD, 0.07)                          # then a fresh dead-man press
    g.on_command(0.07)
    assert g.evaluate(0.07)[0] == 'RUNNING'


def test_too_few_buttons_is_deadman_with_reason():
    g = SafetyGate()
    g.on_joy([0] * 6, 0.0)
    g.on_joy([1] * 6, 0.02)
    state, reason = g.evaluate(0.02)
    assert state == 'DEADMAN' and 'too few buttons' in reason


def test_without_deadman_requirement():
    g = SafetyGate(require_deadman=False)
    assert g.evaluate(0.0)[0] == 'CMD_TIMEOUT'
    g.on_command(0.01)
    assert g.evaluate(0.02)[0] == 'RUNNING'
    g.on_estop(True, 0.03)
    assert g.evaluate(0.03)[0] == 'ESTOP'
    g.on_estop(False, 0.04)                       # no dead-man to re-press: release directly
    g.on_command(0.04)
    assert g.evaluate(0.05)[0] == 'RUNNING'


def test_invalid_configuration():
    with pytest.raises(ValueError):
        SafetyGate(deadman_buttons=())
    with pytest.raises(ValueError):
        SafetyGate(cmd_timeout_sec=0.0)
