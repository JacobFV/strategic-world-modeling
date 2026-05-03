from fastapi.testclient import TestClient

from swm_api.main import app
from swm_api.presets import all_presets


def test_health_and_bootstrap():
    with TestClient(app) as client:
        assert client.get("/api/health").json()["ok"] is True
        models = client.get("/api/world-models").json()
        assert models
        names = {m["name"] for m in models}
        for preset in all_presets():
            assert preset.name in names, f"missing preset {preset.name}"


def test_preset_catalog_endpoint():
    with TestClient(app) as client:
        catalog = client.get("/api/admin/presets").json()
        assert len(catalog) == len(all_presets())
        for entry in catalog:
            assert entry["entities"] >= 2
            assert entry["interactions"] >= 1
            assert entry["examples"] >= 1
            assert entry["instances"] >= 1


def test_preset_compiles_and_has_instances():
    with TestClient(app) as client:
        models = client.get("/api/world-models").json()
        for m in models[:3]:
            full = client.get(f"/api/world-models/{m['id']}").json()
            assert full["compile_status"] in {"compiled", "dirty"}
            instances = client.get(f"/api/world-instances?world_model_id={m['id']}").json()
            assert instances, f"no instances for {m['name']}"


def test_compile_example_instance_contract():
    with TestClient(app) as client:
        model = client.get("/api/world-models").json()[0]
        model_id = model["id"]
        compiled = client.post(f"/api/world-models/{model_id}/compile").json()
        assert compiled["artifact"]["field_registry"]
        field = compiled["artifact"]["field_registry"][0]["path"]
        ex = client.post(
            f"/api/world-models/{model_id}/examples",
            json={
                "title": "sparse smoke",
                "observed_frames": [
                    {"t": 0, "values": [{"field_path": field, "value": 0.2, "confidence": 1}]},
                    {"t": 1, "values": [{"field_path": field, "value": 0.35, "confidence": 1}]},
                ],
            },
        ).json()
        assert ex["id"].startswith("ex_")
        inst = client.post(
            "/api/world-instances",
            json={
                "world_model_id": model_id,
                "name": "Smoke",
                "initial_condition": [{"t": 0, "values": [{"field_path": field, "value": 0.2, "confidence": 1}]}],
            },
        ).json()
        assert inst["id"].startswith("wi_")
