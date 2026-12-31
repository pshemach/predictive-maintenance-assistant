"""Only an approved version from this project's pipeline can be deployed, and the result is checked."""

import io
import json
import sys

import boto3
import pytest
from moto import mock_aws

import deploy_approved as deploy
import serve
from project import PROJECT, repository

REGION, ACCOUNT, BUCKET = "ap-south-1", "123456789012", "test-bucket"
IMAGE = f"{repository(ACCOUNT, REGION)}@sha256:{'a' * 64}"


@pytest.fixture
def sagemaker(monkeypatch):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(name, "testing")
    with mock_aws():
        client = boto3.client("sagemaker", region_name=REGION)
        client.create_model_package_group(ModelPackageGroupName=PROJECT)
        yield client


def register(client, release, status="Approved", image=IMAGE, model=None):
    return client.create_model_package(
        ModelPackageGroupName=PROJECT,
        ModelApprovalStatus=status,
        CustomerMetadataProperties={"release_version": release} if release else {},
        InferenceSpecification={
            "Containers": [{"Image": image, "ModelDataUrl": model or f"s3://{BUCKET}/runs/{release}/model/job/output/model.tar.gz"}],
            "SupportedContentTypes": ["application/json"],
            "SupportedResponseMIMETypes": ["application/json"],
        },
    )


@pytest.mark.parametrize("status", ["PendingManualApproval", "Rejected"])
def test_unapproved_versions_are_blocked(sagemaker, status):
    register(sagemaker, "v1", status)
    with pytest.raises(deploy.Blocked, match="must be Approved"):
        deploy.find_release(sagemaker, ACCOUNT, REGION, BUCKET, 1)


@pytest.mark.parametrize(
    "change",
    [
        {"image": f"{repository(ACCOUNT, REGION)}:latest"},
        {"image": f"999999999999.dkr.ecr.{REGION}.amazonaws.com/other@sha256:{'a' * 64}"},
        {"model": "s3://another-bucket/runs/x/model.tar.gz"},
        {"release": ""},
    ],
)
def test_versions_from_elsewhere_are_blocked(sagemaker, change):
    register(sagemaker, **{"release": "v1", **change})
    with pytest.raises(deploy.Blocked):
        deploy.find_release(sagemaker, ACCOUNT, REGION, BUCKET, 1)


class LocalEndpoint:
    """Answers like the live endpoint, using the real model and serving code."""

    def __init__(self, loaded):
        self.loaded = loaded

    def invoke_endpoint(self, Body, **_):
        return {"Body": io.BytesIO(json.dumps(serve.predict(self.loaded, json.loads(Body))).encode())}


def live(trained, release):
    return LocalEndpoint({"model": trained[0], "threshold": trained[1], "model_version": release})


def test_verification_catches_the_wrong_version_and_open_access(trained, monkeypatch):
    monkeypatch.setattr(deploy, "unsigned_status", lambda region: 403)
    assert deploy.verify(live(trained, "v1"), "v1", REGION)["unsigned_request_status"] == 403
    with pytest.raises(SystemExit, match="Expected release v2"):
        deploy.verify(live(trained, "v1"), "v2", REGION)
    monkeypatch.setattr(deploy, "unsigned_status", lambda region: 200)
    with pytest.raises(SystemExit, match="unsigned"):
        deploy.verify(live(trained, "v1"), "v1", REGION)


def test_deploy_update_and_roll_back(sagemaker, trained, monkeypatch, tmp_path):
    """Deploy version 1, then 2, then 1 again. An unapproved version 3 changes nothing."""
    for release, status in (("v1", "Approved"), ("v2", "Approved"), ("v3", "PendingManualApproval")):
        register(sagemaker, release, status)
    real_verify = deploy.verify
    monkeypatch.setattr(deploy, "unsigned_status", lambda region: 403)
    monkeypatch.setattr(deploy, "verify", lambda _, release, region: real_verify(live(trained, release), release, region))

    def run_deploy(number):
        monkeypatch.setattr(sys, "argv", [
            "deploy_approved.py", "--model-version", str(number), "--bucket", BUCKET, "--output-dir", str(tmp_path),
        ])
        deploy.main()

    def deployed_model():
        (model,) = sagemaker.list_models()["Models"]  # the stack keeps exactly one
        return sagemaker.describe_model(ModelName=model["ModelName"])["PrimaryContainer"]["ModelDataUrl"]

    for number in (1, 2, 1):
        run_deploy(number)
        assert f"/runs/v{number}/" in deployed_model()
        report = json.loads((tmp_path / "deployment.json").read_text())
        assert (report["registry_version"], report["release"]) == (number, f"v{number}")
        assert ACCOUNT not in json.dumps(report)
    before = deployed_model()
    with pytest.raises(SystemExit) as stopped:
        run_deploy(3)
    assert stopped.value.code == 3 and deployed_model() == before
