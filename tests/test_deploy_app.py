"""The application package, its deployment settings and the live checks."""

import copy
import json
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO

import boto3
import pytest

import deploy_app
from project import APP

GOOD = {
    "healthy": (200, {"app_release": "abc", "work_order": None}),
    "at-risk-with-personal-data": (200, {"app_release": "abc", "work_order": {
        "status": "PENDING_SUPERVISOR_APPROVAL", "source": "foundation_model", "fallback_reason": None, "summary": "ok",
    }}),
}


def sender(unsigned=403, change=None):
    answers = copy.deepcopy(GOOD)
    if change:
        change(answers)
    return lambda name, signed: answers[name] if signed else (unsigned, {})


def test_package_is_complete_and_repeatable():
    package, release = deploy_app.build_package()
    assert deploy_app.build_package() == (package, release) and re.fullmatch(r"[a-f0-9]{12}", release)
    names = set(zipfile.ZipFile(BytesIO(package)).namelist())
    assert {"handler.py", "prompts/work_order.md", "schemas/work_order.json"} <= names
    assert not any("cache" in name for name in names)


def test_live_checks_pass_for_a_good_deployment():
    assert deploy_app.verify(sender(), "abc", "foundation_model")["unsigned_request_status"] == 403


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"unsigned": 200}, "unsigned"),
        ({"change": lambda a: a["healthy"][1].update(app_release="old")}, "release old is live"),
        ({"change": lambda a: a["healthy"][1].update(work_order={})}, "healthy machine"),
        ({"change": lambda a: a["at-risk-with-personal-data"][1]["work_order"].update(status="ISSUED")}, "pending"),
        ({"change": lambda a: a["at-risk-with-personal-data"][1]["work_order"].update(source="template")}, "came from"),
        ({"change": lambda a: a["at-risk-with-personal-data"][1]["work_order"].update(summary="Nimal")}, "not masked: Nimal"),
    ],
)
def test_live_checks_catch_problems(options, message):
    with pytest.raises(SystemExit, match=message):
        deploy_app.verify(sender(**options), "abc", "foundation_model")


@pytest.mark.parametrize("outage", [False, True])
def test_deployment_uses_the_published_guardrail_and_chosen_model(monkeypatch, tmp_path, outage):
    applied, uploads = {}, []

    class Client:
        def get_caller_identity(self):
            return {"Account": "123456789012"}

        def put_object(self, **item):
            uploads.append(item["Key"])

        def describe_stacks(self, StackName):
            values = {"Url": "https://example.test/"} if StackName == APP else {
                "GuardrailId": "g1", "GuardrailVersion": "3", "ModelId": "global.anthropic.claude-haiku-4-5-20251001-v1:0",
            }
            return {"Stacks": [{"Outputs": [{"OutputKey": k, "OutputValue": v} for k, v in values.items()]}]}

    class Session:
        def __init__(self, **_):
            pass

        def client(self, _):
            return Client()

    release = deploy_app.build_package()[1]
    source = "template" if outage else "foundation_model"

    def change(answers):
        answers["healthy"][1]["app_release"] = release
        answers["at-risk-with-personal-data"][1]["work_order"]["source"] = source

    monkeypatch.setattr(deploy_app.boto3, "Session", Session)
    monkeypatch.setattr(deploy_app, "apply_stack", lambda _, parameters, **options: applied.update(parameters, **options))
    send = sender(change=change)
    monkeypatch.setattr(
        deploy_app, "call",
        lambda url, body, session: send("healthy" if b"CNC-03" in body else "at-risk-with-personal-data", session is not None),
    )
    monkeypatch.setattr("sys.argv", ["x", "--bucket", "b", "--output-dir", str(tmp_path)] + ["--demo-outage"] * outage)
    deploy_app.main()

    template = deploy_app.TEMPLATE.read_text(encoding="utf-8")
    expected = set(re.findall(r"^  (\w+):$", template.split("Parameters:")[1].split("Resources:")[0], re.MULTILINE))
    assert set(applied) - {"stack", "template"} == expected and applied["stack"] == APP
    assert applied["GuardrailVersion"] == "3" and uploads == [applied["CodeKey"]]
    assert applied["ModelId"] == (deploy_app.OUTAGE_MODEL if outage else "global.anthropic.claude-haiku-4-5-20251001-v1:0")
    assert json.loads((tmp_path / "work-orders.json").read_text(encoding="utf-8"))["demo_outage"] is outage


def test_only_signed_calls_carry_a_signature():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(self.headers.get("Authorization"))
            self.send_response(200 if seen[-1] else 403)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/"
    session = boto3.Session("testing", "testing", region_name="ap-south-1")
    assert deploy_app.call(url, b"{}") == (403, {}) and deploy_app.call(url, b"{}", session) == (200, {})
    server.shutdown()
    assert seen[0] is None and "/ap-south-1/lambda/aws4_request" in seen[1]
