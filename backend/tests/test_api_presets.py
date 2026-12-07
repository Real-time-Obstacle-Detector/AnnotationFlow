"""`/api/v1/presets` routes: CRUD, export/import and use from `POST /jobs`."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from app.core.config import Settings
from tests.support import create_import, make_definition

DEFINITION = make_definition(ratios=(0.8, 0.1, 0.1)).model_dump(mode="json", exclude={"source"})


def create(api: TestClient, name: str = "rod-default", definition: dict[str, Any] | None = None) -> Any:
    """POST a preset."""
    return api.post("/api/v1/presets", json={"name": name, "description": "d", "definition": definition or DEFINITION})


def test_crud(api: TestClient) -> None:
    """Create, list, read, replace and delete a preset."""
    created = create(api)
    assert created.status_code == 201
    preset_id = created.json()["id"]
    assert preset_id.startswith("pre_")

    listing = api.get("/api/v1/presets").json()["items"]
    assert [(item["id"], item["name"]) for item in listing] == [(preset_id, "rod-default")]
    full = api.get(f"/api/v1/presets/{preset_id}").json()
    assert [stage["name"] for stage in full["definition"]["stages"]] == ["validate", "detect", "split", "export"]

    replaced = api.put(
        f"/api/v1/presets/{preset_id}", json={"name": "renamed", "description": "x", "definition": DEFINITION}
    )
    assert replaced.status_code == 200 and replaced.json()["name"] == "renamed"
    assert api.delete(f"/api/v1/presets/{preset_id}").status_code == 204
    missing = api.get(f"/api/v1/presets/{preset_id}")
    assert (missing.status_code, missing.json()["error"]["code"]) == (404, "preset_not_found")


def test_name_must_be_unique(api: TestClient) -> None:
    """A second preset with the same name is `409 preset_name_taken`; replace may keep its own name."""
    first = create(api).json()["id"]
    clash = create(api)
    assert (clash.status_code, clash.json()["error"]["code"]) == (409, "preset_name_taken")
    other = create(api, "other").json()["id"]
    assert (
        api.put(f"/api/v1/presets/{other}", json={"name": "rod-default", "definition": DEFINITION}).status_code == 409
    )
    assert (
        api.put(f"/api/v1/presets/{first}", json={"name": "rod-default", "definition": DEFINITION}).status_code == 200
    )


def test_invalid_definition_is_rejected(api: TestClient) -> None:
    """Presets are validated like jobs (stage order)."""
    bad = {"stages": [{"name": "split"}, {"name": "detect"}]}
    response = create(api, "bad", bad)
    assert (response.status_code, response.json()["error"]["code"]) == (422, "invalid_stage_order")


def test_preset_never_stores_secrets_or_import_ids(api: TestClient) -> None:
    """Keys become `env`, `source` is dropped."""
    stages = [dict(stage) for stage in DEFINITION["stages"]]
    stages[1] = {"name": "detect", "config": {"roboflow": {"api_key": "preset-secret-key-1", "workflow_id": "w"}}}
    payload = {"version": 1, "source": {"import_id": "imp_x"}, "stages": stages}
    preset_id = create(api, "s", payload).json()["id"]
    text = api.get(f"/api/v1/presets/{preset_id}").text
    assert "preset-secret-key-1" not in text and "imp_x" not in text
    assert (
        api.get(f"/api/v1/presets/{preset_id}").json()["definition"]["stages"][1]["config"]["roboflow"]["api_key"]
        == "env"
    )


def test_export_and_import_round_trip(api: TestClient) -> None:
    """The export file can be imported again under a new name; bad files are `422 preset_invalid`."""
    preset_id = create(api, "My Preset!").json()["id"]
    exported = api.get(f"/api/v1/presets/{preset_id}/export")
    assert exported.headers["content-type"] == "application/json"
    assert 'filename="preset-My-Preset.json"' in exported.headers["content-disposition"]

    payload = json.loads(exported.content)
    payload["name"] = "copy"
    ok = api.post("/api/v1/presets/import", files={"file": ("p.json", json.dumps(payload), "application/json")})
    assert ok.status_code == 201
    bad = api.post("/api/v1/presets/import", files={"file": ("p.json", b"not json", "application/json")})
    assert (bad.status_code, bad.json()["error"]["code"]) == (422, "preset_invalid")
    invalid = {"name": "x", "definition": {"stages": [{"name": "split"}]}}
    worse = api.post("/api/v1/presets/import", files={"file": ("p.json", json.dumps(invalid), "application/json")})
    assert (worse.status_code, worse.json()["error"]["code"]) == (422, "preset_invalid")


def test_job_from_preset(api: TestClient, settings: Settings) -> None:
    """`POST /jobs` with `preset_id` and a source expands the stored stages."""
    preset_id = create(api).json()["id"]
    import_id = create_import(settings, ["a.png"])
    response = api.post("/api/v1/jobs", json={"preset_id": preset_id, "source": {"import_id": import_id}})
    assert response.status_code == 202
    job = api.get(f"/api/v1/jobs/{response.json()['job_id']}").json()
    assert [stage["name"] for stage in job["definition"]["stages"]] == ["validate", "detect", "split", "export"]
    assert job["definition"]["source"] == {"import_id": import_id}

    both = api.post("/api/v1/jobs/plan", json={"preset_id": preset_id, "stages": DEFINITION["stages"]})
    assert (both.status_code, both.json()["error"]["code"]) == (422, "ambiguous_definition")
    unknown = api.post("/api/v1/jobs/plan", json={"preset_id": "pre_nope"})
    assert (unknown.status_code, unknown.json()["error"]["code"]) == (404, "preset_not_found")
