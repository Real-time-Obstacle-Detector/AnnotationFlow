"""`ModelSpec` <-> `model.yaml` (CM-01): stable key order on dump, line numbers in validation errors on load.

`classes` may be a list or `from: labels.txt` / `from: data.yaml` (resolved relative to the yaml file). See docs:
04-custom-models/MODEL-SPEC.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from app.shared.model_spec import ModelSpec

KEY_ORDER = (
    "spec_version",
    "name",
    "format",
    "runtime",
    "files",
    "classes",
    "input",
    "output",
    "variant",
    "defaults",
    "notes",
)


class SpecParseError(Exception):
    """The yaml is not a valid spec. `errors` is a list of `{line, message}` (line is 1-based or `None`)."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        super().__init__("; ".join(str(e["message"]) for e in errors))
        self.errors = errors


class _Dumper(yaml.SafeDumper):
    """Writes short numeric lists (`size`, `mean`, `std`) in flow style, as in the docs."""

    def represent_list(self, data: Any) -> yaml.SequenceNode:
        flow = all(isinstance(item, (int, float)) for item in data)
        return self.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


_Dumper.add_representer(list, _Dumper.represent_list)


def spec_to_dict(spec: ModelSpec) -> dict[str, Any]:
    """The spec as an ordered plain dict (JSON-safe: tuples become lists, empty hash maps are dropped)."""
    data = spec.model_dump(mode="json", exclude_none=True)
    if not data["files"].get("sha256"):
        data["files"].pop("sha256", None)
    if not data.get("notes"):
        data.pop("notes", None)
    return {key: data[key] for key in KEY_ORDER if key in data}


def dump_spec(spec: ModelSpec) -> str:
    """Serialise a spec to yaml text."""
    return yaml.dump(spec_to_dict(spec), Dumper=_Dumper, sort_keys=False, allow_unicode=True, default_flow_style=False)


def _line_of(root: yaml.Node | None, loc: tuple[Any, ...]) -> int | None:
    """Line (1-based) of the node a pydantic error location points at; the closest known parent when it is absent."""
    if root is None:
        return None
    node: yaml.Node = root
    line = root.start_mark.line + 1
    for part in loc:
        if isinstance(node, yaml.MappingNode):
            match = next(((k, v) for k, v in node.value if getattr(k, "value", None) == part), None)
            if match is None:
                break
            line, node = match[0].start_mark.line + 1, match[1]
        elif isinstance(node, yaml.SequenceNode) and isinstance(part, int) and part < len(node.value):
            node = node.value[part]
            line = node.start_mark.line + 1
        else:
            break
    return line


def _read_classes(source: str, base_dir: Path | None) -> list[str]:
    """Read class names from a labels.txt (one per line) or a data.yaml (`names` list or dict)."""
    if base_dir is None:
        raise ValueError("classes.from needs the yaml file's folder to find the file; paste the names instead")
    path = (base_dir / source).resolve()
    if not path.is_relative_to(base_dir.resolve()):
        raise ValueError("classes.from must point inside the model folder")
    if not path.is_file():
        raise ValueError(f"classes.from file '{source}' was not found")
    if path.suffix.lower() in (".yaml", ".yml"):
        names = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("names")
        if isinstance(names, dict):
            return [str(names[key]) for key in sorted(names, key=int)]
        if isinstance(names, list):
            return [str(name) for name in names]
        raise ValueError(f"'{source}' has no `names` list or mapping")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_spec(text: str, base_dir: Path | None = None) -> ModelSpec:
    """Parse and validate `model.yaml` text.

    Args:
        text: Yaml content.
        base_dir: Folder of the yaml file, used to resolve `classes.from`.

    Raises:
        SpecParseError: With one entry per problem and its line number.
    """
    try:
        root = yaml.compose(text)
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        raise SpecParseError(
            [{"line": mark.line + 1 if mark else None, "message": f"Invalid YAML: {error}"}]
        ) from error
    if not isinstance(data, dict):
        raise SpecParseError([{"line": 1, "message": "The file must contain a mapping of spec keys."}])
    classes = data.get("classes")
    if isinstance(classes, dict):
        try:
            data["classes"] = _read_classes(str(classes.get("from", "")), base_dir)
        except ValueError as error:
            raise SpecParseError([{"line": _line_of(root, ("classes",)), "message": str(error)}]) from error
    try:
        return ModelSpec.model_validate(data)
    except ValidationError as error:
        problems = []
        for item in error.errors():
            loc = tuple(item["loc"])
            where = ".".join(str(part) for part in loc)
            problems.append(
                {"line": _line_of(root, loc), "message": f"{where}: {item['msg']}" if where else item["msg"]}
            )
        raise SpecParseError(problems) from error
