"""Finds the person's outline with Robust Video Matting on the processor. No graphics card is needed."""
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

sys.modules["openvino_telemetry"] = None  # or every start of OpenVINO reports to Google Analytics; it copes without
import openvino as ov
from openvino import opset13 as ops

MODEL = Path(__file__).resolve().parent.parent / "models/rvm.onnx"
SIZE = (960, 540)
THREADS = 4   # more are hardly faster, and the call needs the processor too
RATIO = 0.4   # the model finds the person at this share of SIZE, then sharpens the edge at full SIZE
# What the model remembers between frames, at this SIZE and RATIO
MEMORY = {"r1i": (1, 16, 108, 192), "r2i": (1, 20, 54, 96), "r3i": (1, 40, 27, 48), "r4i": (1, 64, 14, 24)}
log = logging.getLogger(__name__)


def _fixed(core: ov.Core, path: Path) -> ov.Model:
    """The model for one picture size only, which lets OpenVINO plan everything ahead."""
    model = core.read_model(path)
    ratio = next(p for p in model.get_parameters() if p.friendly_name == "downsample_ratio")
    ratio.output(0).replace(ops.constant(np.array([RATIO], np.float32)).output(0))
    model.remove_parameter(ratio)
    model.reshape({"src": (1, 3, *SIZE[::-1])} | MEMORY)
    return model


class Matte:
    def __init__(self, model: Path = MODEL):
        core = ov.Core()
        # bf16 is about a third faster where the processor has it (AMD Zen 4, Intel Sapphire Rapids), and as good here
        self.precision = "bf16" if "BF16" in core.get_property("CPU", "OPTIMIZATION_CAPABILITIES") else "f32"
        self._net = core.compile_model(_fixed(core, model), "CPU", {
            "PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": THREADS, "INFERENCE_PRECISION_HINT": self.precision})
        self.healthy = True
        self.reset()

    def reset(self):
        """Forget the previous frames."""
        self._memory = {name: np.zeros(shape, np.float32) for name, shape in MEMORY.items()}

    def update(self, frame: np.ndarray) -> np.ndarray:
        """The outline of the person in this frame, 540x960, 0 to 1. All zero, and not healthy, if tracking failed."""
        try:
            small = cv2.cvtColor(cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            picture = np.ascontiguousarray(small.transpose(2, 0, 1)[None], np.float32) / 255
            found = self._net({"src": picture} | self._memory)
            self._memory = {name: found[name.replace("i", "o")] for name in MEMORY}
            self.healthy = True
            return np.clip(found["pha"][0, 0], 0, 1)
        except Exception:
            if self.healthy:
                log.exception("Outline tracking failed; using a fade instead of the blink")
            self.healthy = False
            self.reset()
            return np.zeros(SIZE[::-1], np.float32)
