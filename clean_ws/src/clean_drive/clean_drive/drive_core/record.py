"""Keeps what the model saw and answered during a drive (no ROS). Off unless drive_core is started with record:=true.

On the car the camera is not a ROS topic, so a bag cannot hold the pictures; this is the only place they can be kept.
The folder is shaped like a training sample folder (tools/teach/make_samples.py), so the same code reads both:

    frames.zip    000000.jpg ...  the 320x180 JPEG of each model step (the very bytes the model's picture was decoded from)
    samples.npz   scan [steps, rays] as the model got it, measured_speed, t,
                  model_steering [rad], model_speed [m/s], sent_speed [m/s] (0 at a red light), red_probability, stop,
                  yaw_rate [rad/s, left turn positive] as the model got it (NaN for a model that takes none)
    meta.json     model, counts

A sample here has the model's answer, not a teacher's: `model_steering` is what was driven, not what would have been right.
Nothing is written while the model drives: pictures and scans stay in memory (about 100 kB per second). A write in the
tick stopped the car once: on the Jetson's SD card one took 6.7 s while a bag was being recorded (2026-11-30).
save() puts everything kept so far on disk; drive_core calls it whenever the car is held (dead-man released, inputs
missing) and at the end, so a process that dies loses at most the stretch it was driving. After LIMIT steps nothing more is kept.
"""
import json
import os
import time
import zipfile

import cv2
import numpy as np

LIMIT = 18000            # steps: 30 minutes at 10 per second, about 160 MB of scans
JPEG_QUALITY = 90        # as the training samples, when the model runs without the JPEG round trip


class Recorder:
    def __init__(self, folder, model_name=''):
        self.folder = os.path.abspath(os.path.expanduser(folder))
        os.makedirs(self.folder, exist_ok=True)
        self._jpegs, self._rows, self._scans = [], [], []
        self._model = model_name
        self._started = time.strftime('%Y-%m-%d %H:%M:%S')
        self.steps = 0
        self.saved = 0             # steps that are on disk
        self.full = False

    def add(self, t, rgb, jpeg, ranges_m, measured_speed_mps, sent_speed_mps, decision, yaw_rate_radps=None):
        """One model step. jpeg: the picture as JPEG bytes if the model made one (inputs.Picture.jpeg), else None."""
        if self.steps >= LIMIT:
            self.full = True
            return
        if jpeg is None:
            jpeg = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1]
        self._jpegs.append(bytes(jpeg))
        self._scans.append(np.asarray(ranges_m, dtype=np.float32))
        self._rows.append((t, measured_speed_mps, decision.steering_rad, decision.speed_mps, sent_speed_mps,
                           decision.red_probability, float(decision.stop),
                           float('nan') if yaw_rate_radps is None else yaw_rate_radps))
        self.steps += 1

    def save(self):
        """Everything kept so far to disk. New pictures are appended to frames.zip; samples.npz and meta.json are written
        again under a temporary name and then put in place, so a crash in here leaves the earlier save whole."""
        if self.saved == self.steps and os.path.exists(os.path.join(self.folder, 'meta.json')):
            return self.steps
        with zipfile.ZipFile(os.path.join(self.folder, 'frames.zip'), 'a' if self.saved else 'w', zipfile.ZIP_STORED) as frames:
            for index in range(self.saved, self.steps):
                frames.writestr(f'{index:06d}.jpg', self._jpegs[index])
        if self._rows:
            rows = np.array(self._rows, dtype=np.float32)
            rays = max(len(scan) for scan in self._scans)
            scans = np.full((len(self._scans), rays), np.inf, np.float32)
            for index, scan in enumerate(self._scans):
                scans[index, :len(scan)] = scan
            np.savez_compressed(os.path.join(self.folder, 'samples.tmp.npz'), scan=scans, t=rows[:, 0], measured_speed=rows[:, 1],
                                model_steering=rows[:, 2], model_speed=rows[:, 3], sent_speed=rows[:, 4],
                                red_probability=rows[:, 5], stop=rows[:, 6] > 0.5, yaw_rate=rows[:, 7])
            os.replace(os.path.join(self.folder, 'samples.tmp.npz'), os.path.join(self.folder, 'samples.npz'))
        with open(os.path.join(self.folder, 'meta.tmp.json'), 'w', encoding='utf-8') as f:
            json.dump({'model': self._model, 'started': self._started, 'steps': self.steps, 'stopped_at_limit': self.full,
                       'red_light_steps': int(sum(row[6] for row in self._rows)), 'picture': 'frames.zip NNNNNN.jpg, as the model saw it',
                       'note': 'model_steering / model_speed are the model\'s own answers, not a teacher\'s'}, f, indent=1)
        os.replace(os.path.join(self.folder, 'meta.tmp.json'), os.path.join(self.folder, 'meta.json'))
        self.saved = self.steps
        return self.steps

    def close(self):
        return self.save()
