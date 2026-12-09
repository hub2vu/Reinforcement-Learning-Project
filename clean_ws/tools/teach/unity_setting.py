#!/usr/bin/env python3
"""Change values in Unity's real_car.json while Unity is playing (Unity reads the file once per second).

    tools/teach/unity_setting.py npc_speed_mps=0.4 light_red_s=6 'car_restart_pose="-6.0 -5.4 1 0"'
    tools/teach/unity_setting.py car_restart=123        any other number: car and scene go back to the start
    tools/teach/unity_setting.py fresh_map              Unity writes its map again from the scene as it is now, and this waits for it

Only values that are already in the file can be changed; everything else in the file stays as it is.
Text values need their quotes ('key="text"'). File: $UNITY_SETTINGS, or Assets/StreamingAssets/real_car.json of the Unity
project $CLEAN_UNITY_PROJECT (default /sim/AutoDRIVE, the Unity 6.6 project; set it only to test against another copy).

The map (Logs/sim_map.json: tiles, cones, other cars, lights) is what the teacher's line and the check of a drive are
made from. Unity writes it when Play starts; cones that are moved while it plays are in no file until fresh_map.
(2026-11-29: a set was made with a map from before the cones were moved, and the teacher drove through the new cones.)
"""
import json
import os
import re
import sys
import time

PROJECT = os.environ.get('CLEAN_UNITY_PROJECT') or '/sim/AutoDRIVE'      # the Unity project in use (run_clean.sh passes the variable on)
PATH = os.environ.get('UNITY_SETTINGS', PROJECT + '/Assets/StreamingAssets/real_car.json')
MAP = os.environ.get('UNITY_MAP', PROJECT + '/Logs/sim_map.json')


def _map_written_at():
    try:
        with open(MAP, encoding='utf-8') as f:
            return json.load(f)['written_at_s']
    except (OSError, ValueError, KeyError):                  # not there, or Unity is writing it this moment
        return None


def fresh_map(wait_s=15.0):
    """Has Unity write its map again (map_write gets another number) and returns once the new file can be read.
    Raises TimeoutError when Unity does not write it: not playing, or its scripts are from before 2026-11-29.
    It asks again every 3 s (one request in ten went unanswered on 2026-11-29, while the clock of the computer was
    being set back every 32 s), and counts the wait on the clock that cannot be set back."""
    end = time.monotonic() + wait_s
    before = _map_written_at()
    while before is None and time.monotonic() < end - wait_s + 2.0:      # Unity is writing it this moment
        time.sleep(0.2)
        before = _map_written_at()
    number = int(time.monotonic() * 10) % 90000000
    while time.monotonic() < end:
        number += 1
        change({'map_write': number})
        again = time.monotonic() + 3.0
        while time.monotonic() < min(end, again):
            time.sleep(0.2)
            now = _map_written_at()
            if now is not None and now != before:
                return
    raise TimeoutError(f'Unity did not write {MAP} again within {wait_s:g} s: is it playing (Stop and Play once after its scripts were changed)?')


def change(values):
    """values: {key: text as it is to stand in the file}. Raises KeyError for a key the file does not have."""
    with open(PATH, encoding='utf-8', newline='') as f:
        text = f.read()
    for key, value in values.items():
        text, found = re.subn(r'("%s"\s*:\s*)("[^"]*"|[^,\r\n]+)' % re.escape(key), lambda m: m.group(1) + str(value), text)
        if found != 1:
            raise KeyError(f'"{key}" is not in {PATH}')
    with open(PATH, 'w', encoding='utf-8', newline='') as f:
        f.write(text)


def main():
    if sys.argv[1:] == ['fresh_map']:
        try:
            fresh_map()
        except (KeyError, TimeoutError) as error:
            sys.exit(error.args[0])
        print(f'fresh map: {MAP}')
        return
    if len(sys.argv) < 2 or any('=' not in pair for pair in sys.argv[1:]):
        sys.exit(__doc__)
    try:
        change(dict(pair.split('=', 1) for pair in sys.argv[1:]))
    except KeyError as error:
        sys.exit(error.args[0])
    print('real_car.json: ' + ' '.join(sys.argv[1:]))


if __name__ == '__main__':
    main()
