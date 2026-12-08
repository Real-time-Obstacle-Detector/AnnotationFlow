"""CM-01, CM-02, CM-04, CM-06: model.yaml, format sniffing, layout guess, folder listing and adapter trust.

Model files are generated here: real ONNX files, and for the other formats the few bytes the sniffer looks at.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.errors import ApiError
from app.services.models.custom import fs, guess, sniff, spec_yaml, storage, trust
from app.services.models.custom.onnx_header import NotOnnx, read_onnx_header
from app.shared.model_spec import ModelSpec
from tests.support_models import build_yolo_v8_onnx

ULTRALYTICS_PICKLE = b"\x80\x02cultralytics.nn.tasks\nDetectionModel\n."
STATE_DICT_PICKLE = b"\x80\x02ccollections\nOrderedDict\n)R."
CUSTOM_CODE_PICKLE = b"\x80\x02cmy_project.net\nNet\n."

SPEC_YAML = """\
spec_version: 1
name: Sidewalk detector
format: onnx
files:
  model: best.onnx
classes:
  - person
  - stairs
input:
  size: [640, 640]
output:
  layout: yolo_v8
"""


def zip_file(path: Path, members: dict[str, bytes]) -> Path:
    """Write a zip archive with the given members."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def test_spec_round_trip_keeps_values_and_derives_runtime() -> None:
    spec = spec_yaml.load_spec(SPEC_YAML)
    assert spec.runtime == "rt-onnx"
    again = spec_yaml.load_spec(spec_yaml.dump_spec(spec))
    assert again == spec
    assert "size: [640, 640]" in spec_yaml.dump_spec(spec)


def test_spec_keeps_the_rfdetr_variant() -> None:
    spec = ModelSpec(name="r", format="rfdetr", files={"model": "a.pth"}, classes=["x"], variant="nano")
    assert spec_yaml.load_spec(spec_yaml.dump_spec(spec)).variant == "nano"


@pytest.mark.parametrize(
    ("old", "new", "line", "fragment"),
    [
        ("format: onnx", "format: paddle", 3, "format"),
        ("  layout: yolo_v8", "  layout: banana", 12, "output.layout"),
        ("  - stairs", "  - person", 1, "unique"),
    ],
)
def test_spec_errors_carry_line_numbers(old: str, new: str, line: int, fragment: str) -> None:
    with pytest.raises(spec_yaml.SpecParseError) as caught:
        spec_yaml.load_spec(SPEC_YAML.replace(old, new))
    assert any(item["line"] == line and fragment in item["message"] for item in caught.value.errors)


def test_spec_rejects_broken_yaml() -> None:
    with pytest.raises(spec_yaml.SpecParseError) as caught:
        spec_yaml.load_spec("name: [unclosed")
    assert "Invalid YAML" in caught.value.errors[0]["message"]


def test_classes_from_a_labels_file_stay_inside_the_folder(tmp_path: Path) -> None:
    (tmp_path / "labels.txt").write_text("person\n\nstairs\n")
    (tmp_path / "data.yaml").write_text("names:\n  1: stairs\n  0: person\n")
    listed = "classes:\n  - person\n  - stairs\n"
    for source in ("labels.txt", "data.yaml"):
        spec = spec_yaml.load_spec(SPEC_YAML.replace(listed, f"classes:\n  from: {source}\n"), tmp_path)
        assert spec.class_list == ["person", "stairs"]
    with pytest.raises(spec_yaml.SpecParseError):
        spec_yaml.load_spec(SPEC_YAML.replace(listed, "classes:\n  from: ../secret.txt\n"), tmp_path)


def test_sniff_onnx_reads_shapes_and_metadata_without_onnx_runtime(tmp_path: Path) -> None:
    path = build_yolo_v8_onnx(tmp_path / "best.onnx")
    found = sniff.sniff(path)
    assert found.format == "onnx" and found.confidence == "certain"
    assert found.facts["inputs"] == [{"name": "images", "shape": [1, 3, 64, 64], "dtype": "float32"}]
    assert found.facts["outputs"][0]["shape"] == [1, 6, 16]
    assert guess.parse_names(found.facts["metadata"]["names"]) == ["person", "stairs"]


def test_onnx_header_rejects_other_bytes(tmp_path: Path) -> None:
    path = tmp_path / "x.onnx"
    path.write_bytes(b"not a protobuf at all")
    with pytest.raises(NotOnnx):
        read_onnx_header(path)
    with pytest.raises(sniff.FormatUnknown):
        sniff.sniff(path)


def test_sniff_torch_variants(tmp_path: Path) -> None:
    ultralytics = zip_file(tmp_path / "u.pt", {"a/data.pkl": ULTRALYTICS_PICKLE})
    found = sniff.sniff(ultralytics)
    assert found.format == "ultralytics_pt" and found.needs_deep

    config = json.dumps({"names": {"0": "person"}, "imgsz": [320, 320]}).encode()
    scripted = zip_file(tmp_path / "s.torchscript", {"a/constants.pkl": b"", "a/extra/config.txt": config})
    found = sniff.sniff(scripted)
    assert found.format == "torchscript" and found.facts["classes"] == ["person"]

    weights = zip_file(tmp_path / "w.pt", {"a/data.pkl": STATE_DICT_PICKLE})
    with pytest.raises(sniff.StateDictNeedsAdapter):
        sniff.sniff(weights)
    assert sniff.sniff(weights, "adapter").format == "torch_adapter"

    custom = zip_file(tmp_path / "c.pt", {"a/data.pkl": CUSTOM_CODE_PICKLE})
    with pytest.raises(sniff.FormatUnknown):
        sniff.sniff(custom)


def test_sniffing_a_pickle_never_runs_it(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    payload = b"\x80\x02cos\nsystem\nX" + len(f"touch {marker}").to_bytes(4, "little")
    payload += f"touch {marker}".encode() + b"\x85R."
    with pytest.raises(sniff.FormatUnknown):
        sniff.sniff(zip_file(tmp_path / "evil.pt", {"a/data.pkl": payload}))
    assert not marker.exists()


def test_sniff_tensorflow_formats_and_hf_folder(tmp_path: Path) -> None:
    tflite = tmp_path / "m.tflite"
    tflite.write_bytes(b"\x1c\x00\x00\x00TFL3" + bytes(16))
    assert sniff.sniff(tflite).format == "tflite"

    config = json.dumps({"build_config": {"input_shape": [None, 320, 320, 3]}}).encode()
    keras = sniff.sniff(zip_file(tmp_path / "m.keras", {"config.json": config}))
    assert keras.format == "keras" and keras.facts["inputs"][0]["shape"] == [None, 320, 320, 3]

    hdf = tmp_path / "m.h5"
    hdf.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(16))
    assert sniff.sniff(hdf).format == "keras"

    saved = tmp_path / "saved"
    saved.mkdir()
    (saved / "saved_model.pb").write_bytes(b"x")
    assert sniff.sniff(saved).format == "tf_savedmodel"

    hf = tmp_path / "hf"
    hf.mkdir()
    (hf / "config.json").write_text(json.dumps({"model_type": "detr", "id2label": {"1": "b", "0": "a"}}))
    found = sniff.sniff(hf)
    assert found.format == "hf_detector" and found.facts["classes"] == ["a", "b"]

    with pytest.raises(FileNotFoundError):
        sniff.sniff(tmp_path / "nope.onnx")


ULTRALYTICS_META = {"names": "{0: 'a', 1: 'b'}", "stride": "32"}


@pytest.mark.parametrize(
    ("outputs", "metadata", "classes", "size", "layout"),
    [
        ([("output0", [1, 6, 8400])], ULTRALYTICS_META, 2, (640, 640), "yolo_v8"),
        ([("output0", [1, 300, 6])], ULTRALYTICS_META, 2, (640, 640), "yolo_e2e"),
        ([("out", [1, 8400, 7])], {}, 2, (640, 640), "yolox"),
        ([("out", [1, 25200, 7])], {}, 2, (640, 640), "yolo_v5"),
        ([("logits", [1, 300, 2]), ("pred_boxes", [1, 300, 4])], {}, 2, None, "detr"),
        ([("a", [1, 100, 4]), ("b", [1, 100]), ("c", [1, 100]), ("num_detections", [1])], {}, 2, None, "ssd"),
        ([("out", [1, 3, 8, 8])], {}, 2, None, None),
    ],
)
def test_layout_guess(
    outputs: list[tuple[str, list[int]]],
    metadata: dict[str, str],
    classes: int,
    size: tuple[int, int] | None,
    layout: str | None,
) -> None:
    tensors = [{"name": name, "shape": shape} for name, shape in outputs]
    assert guess.guess_output(tensors, metadata, "onnx", classes, size).layout == layout


@pytest.mark.parametrize(("end2end", "layout"), [("False", "yolo_v8"), ("True", "yolo_e2e")])
def test_layout_guess_from_torchscript_metadata(end2end: str, layout: str) -> None:
    guessed = guess.guess_output([], {"stride": "32", "end2end": end2end}, "torchscript", 80, (640, 640))
    assert guessed.layout == layout and guessed.confidence == "likely"


def test_fs_list_stays_inside_the_allowed_roots(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "user"
    (home / "models").mkdir(parents=True)
    (home / "models" / "best.onnx").write_bytes(b"123")
    outside = tmp_path / "outside"
    outside.mkdir()
    (home / "escape").symlink_to(outside)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))

    listing = fs.list_directory(settings, str(home / "models"))
    assert listing["entries"] == [{"name": "best.onnx", "kind": "file", "size": 3, "looks_like": "onnx"}]
    assert listing["parent"] == str(home.resolve())
    assert fs.list_directory(settings, None)["parent"] is None
    for bad in (str(outside), f"{home}/../outside", str(home / "escape"), "/etc"):
        with pytest.raises(ApiError) as caught:
            fs.list_directory(settings, bad)
        assert caught.value.code == "path_not_allowed"
    with pytest.raises(ApiError) as missing:
        fs.list_directory(settings, str(home / "gone"))
    assert missing.value.code == "path_not_found"


def test_adapter_trust_needs_the_ticked_box_and_the_current_hash(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter.py"
    adapter.write_text("\n".join(f"line {n}" for n in range(60)))
    summary = trust.adapter_summary(adapter)
    sha = str(summary["sha256"])
    assert len(summary["first_lines"]) == 40 and summary["total_lines"] == 60  # type: ignore[arg-type]
    assert trust.require_trust(adapter, {"sha256": sha, "confirmed": True}) == sha
    for bad in (None, {"sha256": sha, "confirmed": False}, {"sha256": "0" * 64, "confirmed": True}):
        with pytest.raises(ApiError) as caught:
            trust.require_trust(adapter, bad)
        assert caught.value.code == "adapter_not_trusted"
    adapter.write_text("changed")
    with pytest.raises(ApiError):
        trust.require_trust(adapter, {"sha256": sha, "confirmed": True})


def test_folder_hash_changes_when_a_file_changes(tmp_path: Path) -> None:
    folder = tmp_path / "saved"
    (folder / "variables").mkdir(parents=True)
    (folder / "saved_model.pb").write_bytes(b"a")
    (folder / "variables" / "v").write_bytes(b"b")
    before = storage.hash_path(folder)
    copied = storage.copy_into(folder, tmp_path / "copy", "saved")
    assert storage.hash_path(copied) == before and storage.size_of(copied) == 2
    (folder / "variables" / "v").write_bytes(b"c")
    assert storage.hash_path(folder) != before
