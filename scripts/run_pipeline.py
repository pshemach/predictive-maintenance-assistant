"""Create or update the SageMaker pipeline, start one run, and wait for the result."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from pipeline_definition import build_definition
from project import JOB_ROLE, PIPELINE_ROLE, PROJECT, role_arn

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "raw" / "ai4i2020.csv"
RUNNING = {"Executing", "Stopping"}


def upload_data(s3, bucket: str, path=DATA_FILE) -> tuple:
    """Store the data under its own hash, so a registered model can be traced to the exact file."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    s3.upload_file(str(path), bucket, f"data/{digest}/{Path(path).name}")
    return f"s3://{bucket}/data/{digest}/", digest


def save_pipeline(sagemaker, definition: dict, role: str):
    settings = {"PipelineName": PROJECT, "PipelineDefinition": json.dumps(definition), "RoleArn": role}
    try:
        sagemaker.describe_pipeline(PipelineName=PROJECT)
    except ClientError as error:
        if error.response["Error"]["Code"] not in ("ResourceNotFound", "ValidationException"):
            raise
        sagemaker.create_pipeline(**settings, ClientRequestToken=hashlib.sha256(os.urandom(16)).hexdigest())
    else:
        sagemaker.update_pipeline(**settings)


def wait(sagemaker, execution_arn: str, poll_seconds: int = 20, timeout_seconds: int = 3600) -> str:
    deadline = time.monotonic() + timeout_seconds
    while True:
        status = sagemaker.describe_pipeline_execution(PipelineExecutionArn=execution_arn)["PipelineExecutionStatus"]
        if status not in RUNNING:
            return status
        if time.monotonic() > deadline:
            raise TimeoutError(f"Still {status} after {timeout_seconds} seconds")
        time.sleep(poll_seconds)


def summarise(sagemaker, execution_arn: str, status: str) -> tuple:
    """Return (exit code, report lines). Success requires a newly registered model version."""
    steps = sagemaker.list_pipeline_execution_steps(PipelineExecutionArn=execution_arn, SortOrder="Ascending")
    lines, model_arn = [f"Pipeline: {status}"], None
    for step in steps["PipelineExecutionSteps"]:
        reason = f" - {step['FailureReason']}" if step.get("FailureReason") else ""
        lines.append(f"  {step['StepName']}: {step.get('StepStatus', 'Unknown')}{reason}")
        model_arn = step.get("Metadata", {}).get("RegisterModel", {}).get("Arn", model_arn)
    if status == "Succeeded" and model_arn:
        return 0, [*lines, f"Registered model version {model_arn.rsplit('/', 1)[-1]}. It is waiting for approval."]
    return 1, [*lines, "No model was registered."]


def save_evaluation(s3, bucket: str, execution_arn: str, folder) -> str:
    """Keep the report, including the reasons when the gate rejects a model."""
    key = f"runs/{execution_arn.rsplit('/', 1)[-1]}/evaluation/evaluation.json"
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
    except ClientError:
        return "The run stopped before it produced an evaluation report."
    (Path(folder) / "evaluation.json").write_text(body, encoding="utf-8")
    failures = json.loads(body)["gate"]["failures"]
    return "Release gate: " + ("passed" if not failures else "rejected - " + "; ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--version", required=True, help="Unique release label")
    parser.add_argument("--training-image", required=True)
    parser.add_argument("--serving-image", required=True)
    parser.add_argument("--region", default="ap-south-1")
    parser.add_argument("--git-commit", default=os.environ.get("GITHUB_SHA", "local"))
    parser.add_argument("--training-instance", default="ml.t3.large")
    parser.add_argument("--processing-instance", default="ml.t3.medium")
    parser.add_argument("--output-dir", default="build/run")
    args = parser.parse_args()

    session = boto3.Session(region_name=args.region)
    account = session.client("sts").get_caller_identity()["Account"]
    s3, sagemaker = session.client("s3"), session.client("sagemaker")

    data_uri, digest = upload_data(s3, args.bucket)
    definition = build_definition(
        bucket=args.bucket,
        data_uri=data_uri,
        data_sha256=digest,
        training_image=args.training_image,
        serving_image=args.serving_image,
        job_role=role_arn(account, JOB_ROLE),
        model_group=PROJECT,
        version=args.version,
        git_commit=args.git_commit,
        training_instance=args.training_instance,
        processing_instance=args.processing_instance,
    )
    save_pipeline(sagemaker, definition, role_arn(account, PIPELINE_ROLE))
    execution_arn = sagemaker.start_pipeline_execution(PipelineName=PROJECT)["PipelineExecutionArn"]
    print(f"Started run {execution_arn.rsplit('/', 1)[-1]} for release {args.version}", flush=True)

    code, lines = summarise(sagemaker, execution_arn, wait(sagemaker, execution_arn))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    lines.append(save_evaluation(s3, args.bucket, execution_arn, output))
    report = "\n".join(lines).replace(account, "<account>")  # this output may be published as evidence
    (output / "summary.txt").write_text(report + "\n", encoding="utf-8")
    print(report)
    sys.exit(code)


if __name__ == "__main__":
    main()
