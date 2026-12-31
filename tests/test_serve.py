"""The serving code answers over HTTP as SageMaker expects, and refuses invalid readings."""

import http.client
import json
import threading
from pathlib import Path

import joblib
import pytest

import serve

SAMPLES = Path(__file__).parents[1] / "data" / "synthetic"
READING = json.loads((SAMPLES / "reading-healthy.json").read_text())


@pytest.fixture(scope="module")
def port(trained, tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    joblib.dump(trained[0], folder / "model.joblib")
    (folder / "metadata.json").write_text(json.dumps({"threshold": trained[1], "model_version": "v-test"}))
    server = serve.create_server(folder, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def send(port, body, content_type="application/json", path="/invocations", method="POST"):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request(method, path, body, {"Content-Type": content_type})
    response = connection.getresponse()
    result = response.status, json.loads(response.read())
    connection.close()
    return result


def test_health_check(port):
    assert send(port, None, path="/ping", method="GET") == (200, {"status": "ok"})


@pytest.mark.parametrize("name,at_risk", [("healthy", False), ("failing", True)])
def test_known_readings(port, name, at_risk):
    status, result = send(port, (SAMPLES / f"reading-{name}.json").read_bytes())
    assert status == 200
    assert result["at_risk"] is at_risk
    assert result["model_version"] == "v-test"
    assert result["at_risk"] == (result["failure_probability"] >= result["threshold"])


@pytest.mark.parametrize(
    "change",
    [
        {"type": "X"}, {"type": ["L"]}, {"torque_nm": "42"}, {"torque_nm": None}, {"torque_nm": True},
        {"torque_nm": -1}, {"torque_nm": float("nan")}, {"torque_nm": 10**400}, {"extra": 1},
    ],
)
def test_invalid_readings_are_refused(port, change):
    status, result = send(port, json.dumps({**READING, **change}))
    assert status == 400 and "error" in result


@pytest.mark.parametrize("body", [b"", b"not json", b"[]", b"{}", b" " * 20_000, b"[" * 10_000])
def test_malformed_bodies_are_refused(port, body):
    assert send(port, body)[0] == 400


def test_wrong_content_type_and_route_are_refused(port):
    assert send(port, json.dumps(READING), content_type="text/csv")[0] == 415
    assert send(port, json.dumps(READING), path="/other")[0] == 404
