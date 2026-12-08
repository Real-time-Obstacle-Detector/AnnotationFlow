"""Model wrappers executed inside runtime hosts.

`RUNNERS` maps a spec format to `"module:Class"`; classes are imported lazily so a host only loads
the packages (torch, onnxruntime, tensorflow, ...) of the format it was asked to run.
"""

from __future__ import annotations

import importlib

RUNNERS: dict[str, str] = {
    "onnx": "runtimes.wrappers.onnx_runner:OnnxRunner",
    "torchscript": "runtimes.wrappers.torchscript_runner:TorchScriptRunner",
    "ultralytics_pt": "runtimes.wrappers.ultralytics_runner:UltralyticsRunner",
    "torch_adapter": "runtimes.wrappers.adapter_runner:AdapterRunner",
    "rfdetr": "runtimes.wrappers.rfdetr_runner:RFDETRRunner",
    "hf_detector": "runtimes.wrappers.hf_runner:HFDetectorRunner",
    "tf_savedmodel": "runtimes.wrappers.tf_runners:SavedModelRunner",
    "keras": "runtimes.wrappers.tf_runners:KerasRunner",
    "tflite": "runtimes.wrappers.tf_runners:TFLiteRunner",
    "hf_grounding_dino": "runtimes.wrappers.openvocab_runners:GroundingDinoRunner",
    "hf_owlv2": "runtimes.wrappers.openvocab_runners:Owlv2Runner",
    "hf_florence2": "runtimes.wrappers.openvocab_runners:Florence2Runner",
    "hf_sam2": "runtimes.wrappers.sam_runner:SamRefiner",
    "dummy": "runtimes.wrappers.dummy:DummyRunner",
}


def get_runner_class(fmt: str) -> type:
    """Import and return the runner class of a format.

    Raises:
        KeyError: For an unknown format.
    """
    target = RUNNERS[fmt]
    module_name, _, class_name = target.partition(":")
    return getattr(importlib.import_module(module_name), class_name)  # type: ignore[no-any-return]
