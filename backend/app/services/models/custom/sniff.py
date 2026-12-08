"""Format sniffer (CM-02): decide what a model file or folder is without executing any of it.

Checks magic bytes, zip listings and, for PyTorch pickles, only the *names* of the globals the pickle references
(`pickletools.genops` never runs code). Real loading happens later, inside a runtime host, after the user agreed.
See docs: 04-custom-models/README "What we auto-detect".
"""

from __future__ import annotations

import json
import pickletools
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.services.models.custom.onnx_header import NotOnnx, read_onnx_header

PICKLE_LIMIT = 64 * 1024 * 1024
HINT_ALIASES = {
    "pytorch": "torchscript",
    "ultralytics": "ultralytics_pt",
    "tensorflow": "tf_savedmodel",
    "tf": "tf_savedmodel",
    "litert": "tflite",
    "huggingface": "hf_detector",
    "hf": "hf_detector",
    "adapter": "torch_adapter",
}
TORCH_SUFFIXES = {".pt", ".pth", ".torchscript", ".ts", ".torch", ".bin"}
SAFE_GLOBAL_PREFIXES = ("torch", "collections", "numpy", "builtins")


class FormatUnknown(Exception):
    """The path is not any of the supported model formats."""


class StateDictNeedsAdapter(Exception):
    """A plain PyTorch state_dict: it needs the adapter path (D21)."""


@dataclass
class Sniffed:
    """Result of sniffing.

    Attributes:
        format: One of the `ModelSpec.format` values.
        confidence: `certain` when a signature matched, `likely` when only the extension did.
        facts: Inputs, outputs, metadata and classes that could be read without a runtime.
        warnings: Things the user should know.
        needs_deep: The file is a pickle; class names need the runtime to load it (after the user agrees).
    """

    format: str
    confidence: str = "certain"
    facts: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    needs_deep: bool = False


def normalise_hint(hint: str | None) -> str | None:
    """Map a UI framework tile name to a format name."""
    if not hint:
        return None
    return HINT_ALIASES.get(hint, hint)


def pickle_globals(data: bytes) -> set[str]:
    """Names (`module.attr`) a pickle would import, found by reading its opcodes only."""
    found: set[str] = set()
    strings: list[str] = []
    try:
        for opcode, argument, _position in pickletools.genops(data):
            if opcode.name in ("GLOBAL", "INST") and isinstance(argument, str):
                found.add(argument.replace(" ", "."))
            elif opcode.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8") and isinstance(
                argument, str
            ):
                strings = [*strings[-1:], argument]
            elif opcode.name == "STACK_GLOBAL" and len(strings) == 2:
                found.add(f"{strings[0]}.{strings[1]}")
    except (ValueError, IndexError, KeyError):
        pass  # a truncated or odd pickle: report what was seen so far
    return found


def _torchscript_facts(archive: zipfile.ZipFile) -> dict[str, Any]:
    """Ultralytics metadata stored in the `config.txt` extra file of a TorchScript archive, if present."""
    for name in archive.namelist():
        if name.endswith("extra/config.txt"):
            try:
                config = json.loads(archive.read(name).decode("utf-8", errors="replace"))
            except ValueError:
                return {}
            names = config.get("names")
            if isinstance(names, dict):
                classes = [str(names[key]) for key in sorted(names, key=int)]
            else:
                classes = [str(n) for n in names] if isinstance(names, list) else []
            return {
                "inputs": [],
                "outputs": [],
                "metadata": {k: str(v) for k, v in config.items() if k != "names"},
                "classes": classes,
                "imgsz": config.get("imgsz"),
            }
    return {}


def _sniff_torch_file(path: Path, hint: str | None) -> Sniffed:
    """Classify a `.pt`/`.pth`-like file: TorchScript, Ultralytics checkpoint, RF-DETR checkpoint or state_dict."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if any(n.endswith("constants.pkl") or "/code/" in n or n.startswith("code/") for n in names):
                return Sniffed("torchscript", "certain", _torchscript_facts(archive))
            pickles = [n for n in names if n.endswith("data.pkl")]
            if not pickles:
                raise FormatUnknown("This zip archive is not a PyTorch checkpoint.")
            info = archive.getinfo(pickles[0])
            if info.file_size > PICKLE_LIMIT:
                raise FormatUnknown(
                    "The checkpoint's pickle is unusually large; export the model to ONNX or TorchScript."
                )
            seen = pickle_globals(archive.read(pickles[0]))
    else:
        if path.stat().st_size > PICKLE_LIMIT * 4:
            raise FormatUnknown("This file is not a recognised model format.")
        seen = pickle_globals(path.read_bytes()[:PICKLE_LIMIT])
        if not seen:
            raise FormatUnknown("This file is not a recognised model format.")
    if any(g.startswith("ultralytics") for g in seen):
        return Sniffed(
            "ultralytics_pt",
            "certain",
            {"inputs": [], "outputs": [], "metadata": {}, "classes": []},
            ["This checkpoint holds pickled Ultralytics code. Class names are read only after you agree to load it."],
            needs_deep=True,
        )
    if any(g.startswith("rfdetr") for g in seen) or hint == "rfdetr":
        return Sniffed(
            "rfdetr", "likely", {"inputs": [], "outputs": [], "metadata": {}, "classes": []}, needs_deep=True
        )
    if seen and all(g.startswith(SAFE_GLOBAL_PREFIXES) for g in seen):
        if hint == "torch_adapter":
            return Sniffed("torch_adapter", "certain", {"inputs": [], "outputs": [], "metadata": {}, "classes": []})
        raise StateDictNeedsAdapter("This is a PyTorch state_dict (weights only).")
    if hint == "torch_adapter":
        return Sniffed(
            "torch_adapter",
            "likely",
            {"inputs": [], "outputs": [], "metadata": {}, "classes": []},
            ["The checkpoint references code classes; the adapter must be able to load it."],
        )
    raise FormatUnknown(
        "This checkpoint pickles its own model code. Export it to TorchScript or ONNX, or register it with an adapter."
    )


def _sniff_directory(path: Path) -> Sniffed:
    """Classify a folder: TF SavedModel or Hugging Face model."""
    if (path / "saved_model.pb").is_file():
        return Sniffed("tf_savedmodel", "certain", {"inputs": [], "outputs": [], "metadata": {}, "classes": []})
    config = path / "config.json"
    if config.is_file():
        try:
            data = json.loads(config.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if data.get("architectures") or data.get("model_type"):
            classes = []
            id2label = data.get("id2label")
            if isinstance(id2label, dict):
                classes = [str(id2label[key]) for key in sorted(id2label, key=int)]
            return Sniffed(
                "hf_detector",
                "likely",
                {
                    "inputs": [],
                    "outputs": [],
                    "metadata": {"model_type": str(data.get("model_type", ""))},
                    "classes": classes,
                },
            )
    raise FormatUnknown("This folder is neither a TensorFlow SavedModel nor a Hugging Face model.")


def sniff(path: Path, hint: str | None = None) -> Sniffed:
    """Detect the format of a model path.

    Args:
        path: File or folder.
        hint: Framework tile the user picked (optional).

    Raises:
        FileNotFoundError: The path does not exist.
        FormatUnknown: Nothing matched.
        StateDictNeedsAdapter: A raw state_dict.
    """
    hint = normalise_hint(hint)
    if not path.exists():
        raise FileNotFoundError(str(path))
    if path.is_dir():
        return _sniff_directory(path)
    suffix = path.suffix.lower()
    with path.open("rb") as handle:
        head = handle.read(16)
    if suffix == ".tflite" or head[4:8] == b"TFL3":
        if head[4:8] != b"TFL3":
            raise FormatUnknown("This .tflite file has no TFLite signature.")
        return Sniffed("tflite", "certain", {"inputs": [], "outputs": [], "metadata": {}, "classes": []})
    if suffix == ".keras":
        if zipfile.is_zipfile(path):
            return Sniffed("keras", "certain", _keras_facts(path))
        raise FormatUnknown("This .keras file is not a Keras archive.")
    if suffix in (".h5", ".hdf5"):
        if head.startswith(b"\x89HDF\r\n\x1a\n"):
            return Sniffed("keras", "likely", {"inputs": [], "outputs": [], "metadata": {}, "classes": []})
        raise FormatUnknown("This file has no HDF5 signature.")
    if suffix == ".onnx":
        try:
            facts = read_onnx_header(path)
        except NotOnnx as error:
            raise FormatUnknown(f"This .onnx file cannot be read: {error}") from error
        return Sniffed("onnx", "certain", facts)
    if suffix in TORCH_SUFFIXES or head[:2] == b"PK" or head[:1] == b"\x80":
        return _sniff_torch_file(path, hint)
    try:
        return Sniffed("onnx", "likely", read_onnx_header(path))
    except NotOnnx:
        pass
    raise FormatUnknown(f"'{path.name}' is not one of the supported model formats.")


def _keras_facts(path: Path) -> dict[str, Any]:
    """Input shape from the config inside a `.keras` archive, when present."""
    try:
        with zipfile.ZipFile(path) as archive:
            config = json.loads(archive.read("config.json"))
    except (KeyError, ValueError, zipfile.BadZipFile):
        return {"inputs": [], "outputs": [], "metadata": {}, "classes": []}
    shape = (config.get("build_config") or {}).get("input_shape")
    inputs = [{"name": "input", "shape": shape, "dtype": "float32"}] if shape else []
    return {
        "inputs": inputs,
        "outputs": [],
        "metadata": {"class_name": str(config.get("class_name", ""))},
        "classes": [],
    }
