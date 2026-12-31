"""Checks the cloud pipeline without AWS: its structure, and each step's real command run locally."""

import json
import shutil
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

import boto3
import joblib
import pytest
from moto import mock_aws
from sklearn.dummy import DummyClassifier

import run_pipeline as run
from pipeline_definition import build_definition
from features import RAW_FEATURES, TARGET

ROOT = Path(__file__).parents[1]
REGION = "ap-south-1"
TRAINING, SERVING = "repo@sha256:train", "repo@sha256:serve"


@pytest.fixture(scope="module")
def definition():
    return build_definition(
        bucket="test-bucket", data_uri="s3://test-bucket/data/abc/", data_sha256="abc", training_image=TRAINING,
        serving_image=SERVING, job_role="role", model_group="models", version="v1", git_commit="c0ffee",
    )


@pytest.fixture(scope="module")
def steps(definition):
    return {step["Name"]: step for step in definition["Steps"]}


def test_a_model_is_registered_only_after_the_gate(steps):
    assert list(steps) == ["Prepare", "Train", "Evaluate", "ReleaseGate"]
    gate = steps["ReleaseGate"]["Arguments"]
    assert [step["Type"] for step in gate["IfSteps"]] == ["RegisterModel"]
    assert [step["Type"] for step in gate["ElseSteps"]] == ["Fail"]


def test_registered_models_wait_for_approval_and_are_traceable(steps):
    register = steps["ReleaseGate"]["Arguments"]["IfSteps"][0]["Arguments"]
    assert register["ModelApprovalStatus"] == "PendingManualApproval"
    assert register["CustomerMetadataProperties"] == {
        "release_version": "v1", "git_commit": "c0ffee", "data_sha256": "abc",
    }
    assert register["InferenceSpecification"]["Containers"] == [
        {"Image": SERVING, "ModelDataUrl": {"Get": "Steps.Train.ModelArtifacts.S3ModelArtifacts"}}
    ]


def test_references_point_to_real_steps_and_outputs(definition, steps):
    text = json.dumps(definition)
    for part in ("train", "validation", "test"):
        assert f"Steps.Prepare.ProcessingOutputConfig.Outputs['{part}'].S3Output.S3Uri" in text
        outputs = steps["Prepare"]["Arguments"]["ProcessingOutputConfig"]["Outputs"]
        assert part in [output["OutputName"] for output in outputs]


def test_images_contain_every_script_the_pipeline_runs(steps):
    training = (ROOT / "Dockerfile").read_text().split("AS training")[1].split("FROM")[0]
    for name, spec in (("Prepare", "AppSpecification"), ("Train", "AlgorithmSpecification"), ("Evaluate", "AppSpecification")):
        folder, script = steps[name]["Arguments"][spec]["ContainerEntrypoint"][1].rsplit("/", 1)
        assert folder == "/opt/program" and f"src/{script}" in training


def test_image_packages_match_the_project():
    pinned = (ROOT / "requirements.txt").read_text().splitlines()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert set(project["dependencies"]) <= set(pinned)


def run_step(steps, name, root):
    """Run a step's own command, with the container's /opt/ml moved under root."""
    arguments = steps[name]["Arguments"]
    spec = arguments.get("AppSpecification") or arguments["AlgorithmSpecification"]
    script = ROOT / "src" / spec["ContainerEntrypoint"][1].rsplit("/", 1)[1]
    command = [str(root / a.removeprefix("/opt/ml/")) if a.startswith("/opt/ml/") else a for a in spec["ContainerArguments"]]
    subprocess.run([sys.executable, str(script), *command], check=True, capture_output=True, text=True)


@pytest.fixture(scope="module")
def executed(steps, tmp_path_factory):
    root = tmp_path_factory.mktemp("opt-ml")
    raw = root / "processing" / "raw"
    raw.mkdir(parents=True)
    shutil.copy(ROOT / "data" / "raw" / "ai4i2020.csv", raw)
    run_step(steps, "Prepare", root)
    for part in ("train", "validation"):
        shutil.copytree(root / "processing" / "data" / part, root / "input" / "data" / part)
    run_step(steps, "Train", root)
    return root


def evaluate_and_branch(steps, executed, model_dir, root):
    """Pack a model as SageMaker does, run the Evaluate step, and apply the gate's condition."""
    processing = root / "processing"
    shutil.copytree(executed / "processing" / "data" / "test", processing / "test")
    (processing / "model").mkdir()
    with tarfile.open(processing / "model" / "model.tar.gz", "w:gz") as tar:
        for item in model_dir.iterdir():
            tar.add(item, arcname=item.name)
    run_step(steps, "Evaluate", root)

    file = steps["Evaluate"]["PropertyFiles"][0]
    output = next(
        o for o in steps["Evaluate"]["Arguments"]["ProcessingOutputConfig"]["Outputs"] if o["OutputName"] == file["OutputName"]
    )
    report = json.loads((root / output["S3Output"]["LocalPath"].removeprefix("/opt/ml/") / file["FilePath"]).read_text())
    (condition,) = steps["ReleaseGate"]["Arguments"]["Conditions"]
    value = report
    for key in condition["LeftValue"]["Std:JsonGet"]["Path"].split("."):
        value = value[key]
    assert condition["Type"] == "Equals"
    return report, "IfSteps" if value == condition["RightValue"] else "ElseSteps"


def test_good_model_takes_the_register_branch(steps, executed, tmp_path):
    report, branch = evaluate_and_branch(steps, executed, executed / "model", tmp_path)
    assert branch == "IfSteps" and report["model_version"] == "v1"


def test_bad_model_takes_the_fail_branch(steps, executed, parts, tmp_path):
    model_dir = tmp_path / "bad-model"
    model_dir.mkdir()
    dummy = DummyClassifier(strategy="most_frequent").fit(parts["train"][RAW_FEATURES], parts["train"][TARGET])
    joblib.dump(dummy, model_dir / "model.joblib")
    (model_dir / "metadata.json").write_text(json.dumps({"threshold": 0.5, "model_version": "bad"}))
    assert evaluate_and_branch(steps, executed, model_dir, tmp_path)[1] == "ElseSteps"


@pytest.fixture
def aws(monkeypatch):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(name, "testing")
    with mock_aws():
        yield


@pytest.mark.parametrize("failures,code", [([], 0), (["recall 0 is below the minimum 0.75"], 1)])
def test_run_command_end_to_end(aws, monkeypatch, tmp_path, capsys, failures, code):
    """Runs twice, so both creating and updating the pipeline are covered."""
    s3 = boto3.client("s3", region_name=REGION)
    s3.create_bucket(Bucket="test-bucket", CreateBucketConfiguration={"LocationConstraint": REGION})

    def finish(sagemaker, execution_arn):
        report = json.dumps({"gate": {"failures": failures}})
        s3.put_object(Bucket="test-bucket", Key=f"runs/{execution_arn.rsplit('/', 1)[-1]}/evaluation/evaluation.json", Body=report)
        return "Failed" if failures else "Succeeded"

    group = "arn:aws:sagemaker:ap-south-1:123456789012:model-package/predictive-maintenance/7"
    step = (
        {"StepName": "RejectModel", "StepStatus": "Failed", "FailureReason": "account 123456789012"} if failures
        else {"StepName": "Register", "StepStatus": "Succeeded", "Metadata": {"RegisterModel": {"Arn": group}}}
    )
    original = run.summarise
    fake = type("Fake", (), {"list_pipeline_execution_steps": lambda self, **_: {"PipelineExecutionSteps": [step]}})()
    monkeypatch.setattr(run, "wait", finish)
    monkeypatch.setattr(run, "summarise", lambda _, arn, status: original(fake, arn, status))
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--bucket", "test-bucket", "--version", "v1", "--training-image", TRAINING,
        "--serving-image", SERVING, "--output-dir", str(tmp_path),
    ])
    for _ in range(2):
        with pytest.raises(SystemExit) as stopped:
            run.main()
        assert stopped.value.code == code
    summary = (tmp_path / "summary.txt").read_text()
    assert ("model version 7" in summary) == (code == 0)
    assert all(reason in summary for reason in failures)
    assert "123456789012" not in summary
    assert (tmp_path / "evaluation.json").exists()


def test_success_requires_a_registered_model():
    fake = type("Fake", (), {"list_pipeline_execution_steps": lambda self, **_: {"PipelineExecutionSteps": []}})()
    assert run.summarise(fake, "x", "Succeeded")[0] == 1
