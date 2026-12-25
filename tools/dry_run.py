"""Can this computer keep up? Runs everything on recorded footage: no camera, no sound, nothing sent to a call.

dry_run.py VIDEO [--minutes 1]
The footage must show someone seated and, for over a second, the same room empty. It is repeated as needed.
Pass: 30 pictures a second, under 0.5% late, under 100 ms added delay, outlines fresh enough to vanish with.
"""
import argparse
import logging
import resource
import threading
import time

import cv2
import numpy as np

from slipring.blink import H, W, Blink
from slipring.engine import OUTLINE_FRESH, Engine
from slipring.hands import HandWatcher
from slipring.matte import Matte

logging.basicConfig(format="%(asctime)s %(name)s: %(message)s")


class Footage:
    """Stands in for the camera: 1080p at 30 pictures a second, decoded while running, as a webcam's are."""
    def __init__(self, path):
        self._path, self._newest, self._closing = path, None, threading.Event()
        threading.Thread(target=self._run, daemon=True).start()
        while self._newest is None:
            time.sleep(0.01)

    def _run(self):
        due = time.monotonic()
        while not self._closing.is_set():
            video = cv2.VideoCapture(self._path)
            step = max(1, round(video.get(cv2.CAP_PROP_FPS) / 30))
            while not self._closing.is_set():
                for _ in range(step):
                    got = video.grab()
                if not got:
                    break
                self._newest = (cv2.resize(video.retrieve()[1], (W, H)), time.monotonic())
                due += 1 / 30
                self._closing.wait(max(0, due - time.monotonic()))

    ok = True
    latest = lambda self: self._newest
    lock = lambda self, face=None: False
    close = lambda self: self._closing.set()


class Silence:
    healthy = True
    play = lambda self, samples, local=False: 0
    stop = lambda self, playing: None


class Nowhere:
    """Does the work of the virtual camera's colour conversion, and drops the result."""
    send = lambda self, frame: cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420)


class TimedMatte(Matte):
    def __init__(self):
        self.times = []
        super().__init__()

    def update(self, frame):
        start = time.perf_counter()
        person = super().update(frame)
        self.times.append(time.perf_counter() - start)
        return person


def exercise(engine, matte, minutes, results):
    try:
        end = time.monotonic() + 90
        while engine.status()["state"] == "STARTING":
            if time.monotonic() > end:
                return print("The footage never showed an empty, still room.")
            time.sleep(0.2)
        engine.delays.clear()
        began, sent, late, first, ages, toggles, refused = time.monotonic(), engine.sent, engine.late, len(matte.times), [], 0, 0
        cpu = time.process_time()
        while (took := time.monotonic() - began) < minutes * 60:
            time.sleep(1.7)
            ages.append(time.monotonic() - engine._pair[2])
            toggles += 1
            refused += not engine.toggle()
        n, outlines = engine.sent - sent, matte.times[first:]
        results += [("pictures a second", f"{n / took:.2f}", n / took > 29.8),
                    ("late", f"{100 * (engine.late - late) / n:.2f}%", (engine.late - late) / n < 0.005),
                    ("added delay p95", f"{np.percentile(engine.delays, 95) * 1e3:.0f} ms", np.percentile(engine.delays, 95) < 0.1),
                    ("oldest outline when vanishing", f"{max(ages) * 1e3:.0f} ms", max(ages) < OUTLINE_FRESH),
                    ("toggles refused", f"{refused} of {toggles}", not refused),
                    ("outline median, p95", f"{np.median(outlines) * 1e3:.1f}, {np.percentile(outlines, 95) * 1e3:.1f} ms", True),
                    ("outlines a second", f"{len(outlines) / took:.1f}", True),
                    ("processor", f"{(time.process_time() - cpu) / took:.1f} cores", True),
                    ("peak memory", f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB", True),
                    ("warnings", " ".join(engine.status()["warnings"]) or "none", engine._matte.healthy and not engine._effect_failed)]
    finally:
        engine.stop()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("video"), a.add_argument("--minutes", type=float, default=1)
    a = a.parse_args()
    footage, matte, blink, results = Footage(a.video), TimedMatte(), Blink(), []
    engine = Engine(footage, matte, HandWatcher, blink, Silence(), Nowhere())
    threading.Thread(target=exercise, args=(engine, matte, a.minutes, results), daemon=True).start()
    engine.run()
    footage.close(), blink.close()
    for name, value, good in results:
        print(f"{'ok  ' if good else 'FAIL'} {name}: {value}")
    raise SystemExit(0 if results and all(good for *_, good in results) else 1)


if __name__ == "__main__":
    main()
