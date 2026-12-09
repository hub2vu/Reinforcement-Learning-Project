#!/usr/bin/env python3
"""Says whether the clock of this WSL is running at the wrong rate (reads only, needs no root).

    tools/teach/wsl_clock.py

When the Windows clock and internet time are some tenths of a second apart, the WSL clock is pulled between the two:
its rate goes 1-2 % off (the kernel's "tick", normally 10000) and it is set back about 0.5 s every 32 s. A drive
recorded meanwhile fails its check ("the clock of this computer was set back"). What to do: README.md, "시계가 고쳐지면".
"""
import ctypes
import sys

TICK = 10000                 # us per kernel tick when the clock runs at its own rate
OFF = 100                    # 1 %: in the 32 s between two looks at internet time that is 0.32 s, close to the 0.4 s that is stepped


class _Timex(ctypes.Structure):                              # struct timex of adjtimex(2); only tick is used
    _fields_ = [('modes', ctypes.c_uint), ('offset', ctypes.c_long), ('freq', ctypes.c_long), ('maxerror', ctypes.c_long),
                ('esterror', ctypes.c_long), ('status', ctypes.c_int), ('constant', ctypes.c_long), ('precision', ctypes.c_long),
                ('tolerance', ctypes.c_long), ('time', ctypes.c_long * 2), ('tick', ctypes.c_long), ('rest', ctypes.c_long * 20)]


def tick():
    state = _Timex()                                         # modes 0: nothing is changed
    ctypes.CDLL('libc.so.6').adjtimex(ctypes.byref(state))
    return state.tick


def problem():
    """'' when the clock runs at its own rate, else one sentence."""
    now = tick()
    if abs(now - TICK) <= OFF:
        return ''
    return (f'the clock of this WSL runs {(now - TICK) / 100:+.2f} % off (kernel tick {now}, normal {TICK}): it is being set back '
            'every 32 s and every drive would fail its check. Set the Windows clock to internet time first (tools/teach/README.md)')


if __name__ == '__main__':
    sys.exit(problem() or print(f'the clock of this WSL runs at its own rate (kernel tick {tick()})'))
