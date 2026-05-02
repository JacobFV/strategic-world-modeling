from fastapi.testclient import TestClient

from swm_api.main import app


def test_health_and_bootstrap():
    with TestClient(app) as client:
        assert client.get("/api/health").json()["ok"] is True
        models = client.get("/api/world-models").json()
        assert models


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
