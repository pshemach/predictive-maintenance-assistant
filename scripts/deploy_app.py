"""Package and deploy the work order function, then check it live with fabricated requests."""

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

from deploy_approved import apply_stack
from project import APP, APP_SETUP, PROJECT, role_arn

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "infra" / "app.yaml"
REQUESTS = ROOT / "data" / "synthetic" / "requests"
OUTAGE_MODEL = "global.anthropic.demonstration-outage"  # does not exist, so every call to it fails


def build_package(folder: Path = ROOT / "app") -> tuple[bytes, str]:
    """Return the zip and its release label. The same code always gives the same label."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(p for p in folder.rglob("*") if p.suffix in (".py", ".md", ".json")):
            entry = zipfile.ZipInfo(path.relative_to(folder).as_posix(), (2026, 1, 1, 0, 0, 0))
            entry.external_attr = 0o644 << 16
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, path.read_bytes().replace(b"\r\n", b"\n"))
    package = buffer.getvalue()
    return package, hashlib.sha256(package).hexdigest()[:12]


def stack_outputs(cloudformation, stack: str) -> dict:
    outputs = cloudformation.describe_stacks(StackName=stack)["Stacks"][0].get("Outputs", [])
    return {output["OutputKey"]: output["OutputValue"] for output in outputs}


def call(url: str, body: bytes, session=None) -> tuple[int, dict]:
    """Send one request, signed when a session is given. Return the status and the parsed body."""
    headers = {"Content-Type": "application/json"}
    if session:
        request = AWSRequest("POST", url, data=body, headers=headers)
        SigV4Auth(session.get_credentials().get_frozen_credentials(), "lambda", session.region_name).add_auth(request)
        headers = dict(request.headers)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=185) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        try:
            return error.code, json.loads(error.read())
        except ValueError:
            return error.code, {}


def verify(send, release: str, expected_source: str) -> dict:
    """send(name, signed) returns (status, body). Check access, both paths and personal data."""

    def require(condition, message):
        if not condition:
            raise SystemExit(f"Live check failed: {message}")

    status, _ = send("healthy", signed=False)
    require(status == 403, f"an unsigned request returned HTTP {status} instead of 403")

    healthy_status, healthy = send("healthy", signed=True)
    require(healthy_status == 200, f"the healthy request returned HTTP {healthy_status}")
    require(healthy["app_release"] == release, f"release {healthy['app_release']} is live instead of {release}")
    require(healthy["work_order"] is None, "a healthy machine got a work order")

    risk_status, at_risk = send("at-risk-with-personal-data", signed=True)
    require(risk_status == 200, f"the at-risk request returned HTTP {risk_status}")
    order = at_risk["work_order"]
    require(order and order["status"] == "PENDING_SUPERVISOR_APPROVAL", "the work order is not pending approval")
    require(
        order["source"] == expected_source,
        f"the draft came from {order['source']} ({order['fallback_reason']}) instead of {expected_source}",
    )
    text = json.dumps(at_risk)
    leaked = [value for value in ("Nimal", "Perera", "EMP-1042", "852341234V", "077 123 4567", "example.com") if value in text]
    require(not leaked, f"these fabricated values were not masked: {', '.join(leaked)}")
    return {"unsigned_request_status": status, "healthy": healthy, "at_risk": at_risk}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--region", default="ap-south-1")
    parser.add_argument("--demo-outage", action="store_true", help="Deploy with an unusable model, to show the fallback")
    parser.add_argument("--output-dir", default="build/app")
    args = parser.parse_args()

    session = boto3.Session(region_name=args.region)
    account = session.client("sts").get_caller_identity()["Account"]
    cloudformation = session.client("cloudformation")
    setup = stack_outputs(cloudformation, APP_SETUP)

    package, release = build_package()
    key = f"app/{release}.zip"
    session.client("s3").put_object(Bucket=args.bucket, Key=key, Body=package)
    print(f"Deploying application release {release}", flush=True)
    apply_stack(
        cloudformation,
        {
            "CodeBucket": args.bucket,
            "CodeKey": key,
            "Release": release,
            "RoleArn": role_arn(account, APP),
            "EndpointName": PROJECT,
            "GuardrailId": setup["GuardrailId"],
            "GuardrailVersion": setup["GuardrailVersion"],
            "ModelId": OUTAGE_MODEL if args.demo_outage else setup["ModelId"],
        },
        stack=APP,
        template=TEMPLATE,
    )
    url = stack_outputs(cloudformation, APP)["Url"]

    def send(name, signed):
        return call(url, (REQUESTS / f"{name}.json").read_bytes(), session if signed else None)

    report = {
        "app_release": release,
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "demo_outage": args.demo_outage,
        "guardrail_version": setup["GuardrailVersion"],
        **verify(send, release, "template" if args.demo_outage else "foundation_model"),
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "work-orders.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
