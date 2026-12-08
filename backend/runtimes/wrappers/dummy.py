"""`DummyRunner`: a runner without a model, used by the protocol, host-client and pool tests.

It "detects" one box covering the centre of every image. Test hooks (documented because they are
deliberate) key on the model file name: `crashonce` kills the host on the first prediction only (a marker
file next to the model remembers it), `crash` kills it every time, `hang` sleeps for a minute and `boom`
raises a predict error.
"""

from __future__ import annotations

import os
import time

import numpy as np

from runtimes.datatypes import PredictParams, RawDetection, RunnerInfo
from runtimes.wrappers.base import BaseRunner, PredictError


class DummyRunner(BaseRunner):
    """Deterministic fake: one centred box per image."""

    name = "dummy"
    formats = ("dummy",)

    def load(self) -> RunnerInfo:
        """Report the configured classes and the requested device."""
        if not self.class_names:
            self.class_names = ["thing"]
        return RunnerInfo(
            classes=self.class_names, input_size=[64, 64], device=self.requested_device.replace("auto", "cpu")
        )

    def predict(self, image: np.ndarray, params: PredictParams) -> list[RawDetection]:
        """Return one box covering the middle quarter of the image."""
        height, width = image.shape[:2]
        name = str(self.spec.path.name)
        marker = self.spec.path.with_suffix(".crashed")
        if "crashonce" in name and not marker.exists():
            marker.write_text("1")
            os._exit(3)
        if "crash" in name and "crashonce" not in name:
            os._exit(3)
        if "hang" in name:
            time.sleep(60)
        if "boom" in name:
            raise PredictError("boom")
        return [RawDetection(width * 0.25, height * 0.25, width * 0.75, height * 0.75, 0.9, 0, self.name_for(0))]
