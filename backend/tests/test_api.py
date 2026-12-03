import json

from tests.conftest import jpeg_bytes, road_image


def post(client, data, name="frame.jpg", **form):
    return client.post("/api/perceive", files={"file": (name, data, "image/jpeg")}, data=form)


def test_health_does_not_load_models(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_perceive_returns_annotated_image_and_metadata(client, stub):
    r = post(client, jpeg_bytes(road_image()), lanes="true", depth="false", conf="0.4")
    assert r.status_code == 200
    body = r.json()
    assert body["image"].startswith("data:image/jpeg;base64,")
    assert body["objects"][0]["distance_m"] == 12.3
    assert {"lanes", "latency_ms", "fps"} <= body.keys()
    assert stub.reset_calls == 1  # each upload starts with fresh tracks


def test_corrupt_image_rejected(client, stub):
    assert post(client, b"definitely not an image").status_code == 400


def test_empty_file_rejected(client, stub):
    assert post(client, b"").status_code == 400


def test_missing_file_rejected(client, stub):
    assert client.post("/api/perceive").status_code == 422


def test_conf_out_of_range_rejected(client, stub):
    assert post(client, jpeg_bytes(road_image()), conf="5").status_code == 422


def test_oversized_upload_rejected(client, stub, monkeypatch):
    monkeypatch.setattr("app.main.MAX_UPLOAD_BYTES", 100)
    assert post(client, jpeg_bytes(road_image())).status_code == 413


def test_pipeline_failure_returns_500_without_details(client, monkeypatch):
    def boom():
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr("app.main.get_pipeline", boom)
    r = post(client, jpeg_bytes(road_image()))
    assert r.status_code == 500 and "secret" not in r.text


def test_websocket_stream(client, stub):
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_bytes(jpeg_bytes(road_image()))
        msg = json.loads(ws.receive_text())
        assert msg["image"].startswith("data:image/jpeg")
        ws.send_bytes(b"garbage")  # bad frame must not kill the stream
        assert "error" in json.loads(ws.receive_text())
        ws.send_bytes(jpeg_bytes(road_image()))
        assert "objects" in json.loads(ws.receive_text())
    assert stub.reset_calls >= 1


def test_benchmark_empty_when_not_run(client, monkeypatch, tmp_path):
    monkeypatch.setattr("app.main.BENCHMARK_FILE", tmp_path / "none.json")
    assert client.get("/api/benchmark").json() == {"results": []}


def test_benchmark_returns_saved_results(client, monkeypatch, tmp_path):
    f = tmp_path / "b.json"
    f.write_text(json.dumps({"results": [{"model": "a.pt", "fps": 10}]}))
    monkeypatch.setattr("app.main.BENCHMARK_FILE", f)
    assert client.get("/api/benchmark").json()["results"][0]["model"] == "a.pt"


def test_benchmark_survives_corrupt_file(client, monkeypatch, tmp_path):
    f = tmp_path / "b.json"
    f.write_text("{not json")
    monkeypatch.setattr("app.main.BENCHMARK_FILE", f)
    assert client.get("/api/benchmark").json() == {"results": []}


def test_cors_allows_dev_frontend(client):
    r = client.options("/api/perceive", headers={
        "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
