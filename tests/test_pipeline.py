"""Checks the cloud pipeline without AWS: its structure, and each step's real command run locally."""

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

pytest.importorskip("sagemaker", reason="install requirements-pipeline.txt to test the cloud pipeline")

import boto3
import joblib
from moto import mock_aws
from sklearn.dummy import DummyClassifier

from features import RAW_FEATURES, TARGET

ROOT = Path(__file__).parents[1]
BUCKET = "test-bucket"
ROLE = "arn:aws:iam::111122223333:role/test"
CONTAINER = "/opt/ml/processing"


@pytest.fixture(scope="module")
def built():
    """The generated pipeline definition, and the code bundle each processing step would download."""
    with pytest.MonkeyPatch.context() as patch, mock_aws():
        patch.setenv("AWS_DEFAULT_REGION", "")  # restored afterwards; run.py must set it itself
        for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
            patch.setenv(name, "testing")
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=BUCKET)

        import run

        pipeline = run.build_pipeline(
            run.make_session("us-east-1", BUCKET), ROLE, BUCKET, "pipeline", "models", "ml.m5.large"
        )
        definition = json.loads(pipeline.definition())
        bundles = {}
        for step in definition["Steps"]:
            for item in step["Arguments"].get("ProcessingInputs", []):
                if item["InputName"] == "code":
                    key = item["S3Input"]["S3Uri"].removeprefix(f"s3://{BUCKET}/") + "sourcedir.tar.gz"
                    bundles[step["Name"]] = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    return {step["Name"]: step for step in definition["Steps"]}, bundles


def test_a_model_is_registered_only_after_the_gate(built):
    steps, _ = built
    assert list(steps) == ["Prepare", "Train", "Evaluate", "ReleaseGate"]
    gate = steps["ReleaseGate"]["Arguments"]
    assert [step["Type"] for step in gate["IfSteps"]] == ["RegisterModel"]
    assert [step["Type"] for step in gate["ElseSteps"]] == ["Fail"]


def test_registered_models_wait_for_approval_and_are_traceable(built):
    register = built[0]["ReleaseGate"]["Arguments"]["IfSteps"][0]["Arguments"]
    assert register["ModelApprovalStatus"] == "PendingManualApproval"
    assert set(register["CustomerMetadataProperties"]) == {"git_commit", "data_sha256"}
    container = register["InferenceSpecification"]["Containers"][0]
    assert container["ModelDataUrl"] == {"Get": "Steps.Train.ModelArtifacts.S3ModelArtifacts"}


def test_container_matches_the_pinned_scikit_learn(built):
    pinned = next(
        line.split("==")[1] for line in (ROOT / "requirements-dev.txt").read_text().splitlines()
        if line.startswith("scikit-learn==")
    )
    major, minor, _ = pinned.split(".")
    steps = built[0]
    images = [steps[name]["Arguments"]["AppSpecification"]["ImageUri"] for name in ("Prepare", "Evaluate")]
    images.append(steps["Train"]["Arguments"]["AlgorithmSpecification"]["TrainingImage"])
    assert all(f"sagemaker-scikit-learn:{major}.{minor}-" in image for image in images)


def run_processing(built, name, script, root):
    """Run a step's own arguments and uploaded code, with container paths moved under root."""
    steps, bundles = built
    code = root / f"{name}-code"
    with tarfile.open(fileobj=io.BytesIO(bundles[name])) as tar:
        tar.extractall(code)  # our own bundle, built a moment ago
    arguments = [
        str(root) + item.removeprefix(CONTAINER) if item.startswith(CONTAINER) else item
        for item in steps[name]["Arguments"]["AppSpecification"]["ContainerArguments"]
    ]
    subprocess.run([sys.executable, str(code / script), *arguments], check=True, capture_output=True, text=True)
    return code


def pack(model_dir, destination):
    destination.mkdir()
    with tarfile.open(destination / "model.tar.gz", "w:gz") as tar:
        for item in model_dir.iterdir():
            tar.add(item, arcname=item.name)


def branch_taken(built, root):
    """Read the report where the condition step looks for it, and apply the condition."""
    steps, _ = built
    file = steps["Evaluate"]["PropertyFiles"][0]
    output = next(
        item for item in steps["Evaluate"]["Arguments"]["ProcessingOutputConfig"]["Outputs"]
        if item["OutputName"] == file["OutputName"]
    )
    folder = root / output["S3Output"]["LocalPath"].removeprefix(f"{CONTAINER}/")
    value = json.loads((folder / file["FilePath"]).read_text())
    (condition,) = steps["ReleaseGate"]["Arguments"]["Conditions"]
    for key in condition["LeftValue"]["Std:JsonGet"]["Path"].split("."):
        value = value[key]
    assert condition["Type"] == "Equals"
    return "IfSteps" if value == condition["RightValue"] else "ElseSteps"


@pytest.fixture(scope="module")
def executed(built, tmp_path_factory):
    root = tmp_path_factory.mktemp("container")
    (root / "raw").mkdir()
    shutil.copy(ROOT / "data" / "raw" / "ai4i2020.csv", root / "raw")
    code = run_processing(built, "Prepare", "prepare.py", root)
    environment = {
        **os.environ,
        "SM_MODEL_DIR": str(root / "trained"),
        "SM_CHANNEL_TRAIN": str(root / "data" / "train"),
        "SM_CHANNEL_VALIDATION": str(root / "data" / "validation"),
    }
    subprocess.run([sys.executable, str(code / "train.py")], check=True, capture_output=True, env=environment)
    shutil.copytree(root / "data" / "test", root / "test")
    return root


def test_good_model_takes_the_register_branch(built, executed, tmp_path):
    root = tmp_path / "good"
    shutil.copytree(executed / "test", root / "test")
    pack(executed / "trained", root / "model")
    run_processing(built, "Evaluate", "evaluate.py", root)
    assert branch_taken(built, root) == "IfSteps"


def test_bad_model_takes_the_fail_branch(built, executed, parts, tmp_path):
    root = tmp_path / "bad"
    shutil.copytree(executed / "test", root / "test")
    trained = root / "trained"
    trained.mkdir()
    dummy = DummyClassifier(strategy="most_frequent").fit(parts["train"][RAW_FEATURES], parts["train"][TARGET])
    joblib.dump(dummy, trained / "model.joblib")
    (trained / "metadata.json").write_text(json.dumps({"threshold": 0.5}))
    pack(trained, root / "model")
    run_processing(built, "Evaluate", "evaluate.py", root)
    assert branch_taken(built, root) == "ElseSteps"


def test_model_archive_can_serve_on_its_own(executed, tmp_path):
    """Only the archive's own code folder is importable, as in the serving container."""
    shutil.copytree(executed / "trained", tmp_path / "model")
    reading = {
        "type": "L", "air_temperature_k": 298.1, "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1551, "torque_nm": 42.8, "tool_wear_min": 0,
    }
    script = (
        "import json,sys,inference as i;"
        "m=i.model_fn(sys.argv[1]);"
        "print(i.output_fn(i.predict_fn(i.input_fn(sys.argv[2],'application/json'),m),'application/json')[0])"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "model"), json.dumps(reading)],
        cwd=tmp_path / "model" / "code", capture_output=True, text=True, check=True,
        env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
    )
    assert json.loads(result.stdout.splitlines()[-1])["at_risk"] is False


class FakeClient:
    def __init__(self, steps):
        self.steps = steps

    def list_pipeline_execution_steps(self, **_):
        return {"PipelineExecutionSteps": self.steps}


def test_run_reports_success_only_when_a_model_was_registered():
    from run import summarise

    registered = {"StepName": "Register", "StepStatus": "Succeeded", "Metadata": {"RegisterModel": {"Arn": "arn:v1"}}}
    rejected = {"StepName": "RejectModel", "StepStatus": "Failed", "FailureReason": "below the minimum"}
    assert summarise(FakeClient([registered]), "x", "Succeeded")[0] == 0
    assert summarise(FakeClient([]), "x", "Succeeded")[0] == 1
    code, lines = summarise(FakeClient([rejected]), "x", "Failed")
    assert code == 1 and any("below the minimum" in line for line in lines)
