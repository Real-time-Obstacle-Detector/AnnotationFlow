"""Header-only ONNX reader: input and output shapes and custom metadata, without the `onnx` package.

The core env is light (no onnx, no onnxruntime), yet the Add-your-model flow must show what an `.onnx` file
contains before any runtime env is installed. This reads just the protobuf fields it needs
(`ModelProto.graph`, `metadata_props`) straight from the file. See docs: 04-custom-models/README (auto-detect).
"""

from __future__ import annotations

import mmap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ELEM_TYPES = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
}


class NotOnnx(ValueError):
    """The bytes are not a readable ONNX `ModelProto`."""


def _varint(buf: memoryview, pos: int) -> tuple[int, int]:
    """Read one varint at `pos`; return `(value, next position)`."""
    result = shift = 0
    while True:
        if pos >= len(buf) or shift > 63:
            raise NotOnnx("truncated varint")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def fields(buf: memoryview) -> Iterator[tuple[int, int, int | memoryview]]:
    """Yield `(field number, wire type, value)`: an int for varints and fixed widths, a view for length-delimited."""
    pos = 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
            yield number, wire, value
        elif wire == 2:
            length, pos = _varint(buf, pos)
            if pos + length > len(buf):
                raise NotOnnx("length-delimited field runs past the end")
            yield number, wire, buf[pos : pos + length]
            pos += length
        elif wire == 1:
            yield number, wire, int.from_bytes(buf[pos : pos + 8], "little")
            pos += 8
        elif wire == 5:
            yield number, wire, int.from_bytes(buf[pos : pos + 4], "little")
            pos += 4
        else:
            raise NotOnnx(f"unsupported wire type {wire}")


def _text(value: int | memoryview) -> str:
    """Decode a length-delimited field as UTF-8 text."""
    assert isinstance(value, memoryview)
    return bytes(value).decode("utf-8", errors="replace")


def _value_info(buf: memoryview) -> dict[str, Any]:
    """Parse a `ValueInfoProto` into `{name, shape, dtype}`."""
    info: dict[str, Any] = {"name": "", "shape": [], "dtype": "unknown"}
    for number, _wire, value in fields(buf):
        if number == 1:
            info["name"] = _text(value)
        elif number == 2 and isinstance(value, memoryview):
            for t_number, _w, tensor in fields(value):
                if t_number == 1 and isinstance(tensor, memoryview):  # tensor_type
                    for f_number, _w2, item in fields(tensor):
                        if f_number == 1 and isinstance(item, int):
                            info["dtype"] = ELEM_TYPES.get(item, f"type_{item}")
                        elif f_number == 2 and isinstance(item, memoryview):  # shape
                            info["shape"] = _shape(item)
    return info


def _shape(buf: memoryview) -> list[int | str]:
    """Parse a `TensorShapeProto`; dynamic dimensions become their symbolic name or `"?"`."""
    dims: list[int | str] = []
    for number, _wire, value in fields(buf):
        if number != 1 or not isinstance(value, memoryview):
            continue
        dim: int | str = "?"
        for d_number, _w, item in fields(value):
            if d_number == 1 and isinstance(item, int):
                dim = item
            elif d_number == 2:
                dim = _text(item) or "?"
        dims.append(dim)
    return dims


def read_onnx_header(path: Path) -> dict[str, Any]:
    """Return `{inputs, outputs, metadata}` of an ONNX file.

    Inputs that are also initialisers (weights listed as inputs by old exporters) are left out.

    Raises:
        NotOnnx: If the file is not an ONNX model.
    """
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        view = memoryview(mapped)
        try:
            return _parse_model(view)
        finally:
            view.release()


def _parse_model(view: memoryview) -> dict[str, Any]:
    """Walk `ModelProto` and its graph."""
    graph: memoryview | None = None
    metadata: dict[str, str] = {}
    try:
        for number, _wire, value in fields(view):
            if number == 7 and isinstance(value, memoryview):
                graph = value
            elif number == 14 and isinstance(value, memoryview):
                key = text = ""
                for m_number, _w, item in fields(value):
                    if m_number == 1:
                        key = _text(item)
                    elif m_number == 2:
                        text = _text(item)
                metadata[key] = text
        if graph is None:
            raise NotOnnx("no graph in the model")
        inputs: list[dict[str, Any]] = []
        outputs: list[dict[str, Any]] = []
        initializers: set[str] = set()
        for number, _wire, value in fields(graph):
            if not isinstance(value, memoryview):
                continue
            if number == 5:
                for t_number, _w, item in fields(value):
                    if t_number == 8:
                        initializers.add(_text(item))
            elif number == 11:
                inputs.append(_value_info(value))
            elif number == 12:
                outputs.append(_value_info(value))
    except (IndexError, ValueError) as error:
        raise NotOnnx(str(error)) from error
    inputs = [item for item in inputs if item["name"] not in initializers]
    if not inputs or not outputs:
        raise NotOnnx("the graph has no inputs or outputs")
    return {"inputs": inputs, "outputs": outputs, "metadata": metadata}
