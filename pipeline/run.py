"""Create or update the SageMaker pipeline, start one run, and wait for the result."""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

# The role is created with least privilege in infra/bootstrap.yaml, so skip the SDK's own IAM check.
os.environ.setdefault("SAGEMAKER_VALIDATE_ROLE", "false")

import boto3
from sagemaker.core.workflow.pipeline_context import PipelineSession

from definition import build_pipeline

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "raw" / "ai4i2020.csv"
SDK_CONFIG = {
    "SchemaVersion": "1.0",
    "SageMaker": {"PythonSDK": {"Modules": {"TelemetryOptOut": True}}},
}
RUNNING = {"Executing", "Stopping"}


def make_session(region: str, bucket: str) -> PipelineSession:
    os.environ["AWS_DEFAULT_REGION"] = region  # parts of the SDK ignore the session's region
    return PipelineSession(
        boto_session=boto3.Session(region_name=region), default_bucket=bucket, sagemaker_config=SDK_CONFIG
    )


def upload_data(session, bucket: str, path=DATA_FILE) -> tuple:
    """Store the data under its own hash, so a registered model can be traced to the exact file."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    prefix = f"data/{digest}"
    session.boto_session.client("s3").upload_file(str(path), bucket, f"{prefix}/{Path(path).name}")
    return f"s3://{bucket}/{prefix}/", digest


def wait(client, execution_arn: str, poll_seconds: int = 20, timeout_seconds: int = 3600) -> dict:
    deadline = time.monotonic() + timeout_seconds
    while True:
        execution = client.describe_pipeline_execution(PipelineExecutionArn=execution_arn)
        status = execution["PipelineExecutionStatus"]
        if status not in RUNNING:
            return execution
        if time.monotonic() > deadline:
            raise TimeoutError(f"Still {status} after {timeout_seconds} seconds: {execution_arn}")
        time.sleep(poll_seconds)


def summarise(client, execution_arn: str, status: str) -> tuple:
    """Return (exit code, report lines). Success requires a newly registered model version."""
    steps = client.list_pipeline_execution_steps(PipelineExecutionArn=execution_arn, SortOrder="Ascending")
    lines, model_arn = [f"Pipeline: {status}"], None
    for step in steps["PipelineExecutionSteps"]:
        reason = f" - {step['FailureReason']}" if step.get("FailureReason") else ""
        lines.append(f"  {step['StepName']}: {step.get('StepStatus', 'Unknown')}{reason}")
        model_arn = step.get("Metadata", {}).get("RegisterModel", {}).get("Arn", model_arn)
    if status == "Succeeded" and model_arn:
        return 0, [*lines, f"Registered, waiting for approval: {model_arn}"]
    return 1, [*lines, "No model was registered."]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role-arn", required=True, help="SageMaker execution role")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--pipeline-name", default="predictive-maintenance")
    parser.add_argument("--model-group", default="predictive-maintenance")
    parser.add_argument("--instance-type", default="ml.m5.large")
    parser.add_argument("--git-commit", default=os.environ.get("GITHUB_SHA", "local"))
    args = parser.parse_args()

    session = make_session(args.region, args.bucket)
    data_uri, digest = upload_data(session, args.bucket)
    pipeline = build_pipeline(
        session, args.role_arn, args.bucket, args.pipeline_name, args.model_group, args.instance_type
    )
    pipeline.upsert(role_arn=args.role_arn, tags=[{"Key": "project", "Value": "predictive-maintenance"}])

    client = session.boto_session.client("sagemaker")
    execution_arn = client.start_pipeline_execution(
        PipelineName=args.pipeline_name,
        PipelineParameters=[
            {"Name": "InputDataUri", "Value": data_uri},
            {"Name": "DataSha256", "Value": digest},
            {"Name": "GitCommit", "Value": args.git_commit},
        ],
    )["PipelineExecutionArn"]
    print(f"Started {execution_arn}", flush=True)

    execution = wait(client, execution_arn)
    code, lines = summarise(client, execution_arn, execution["PipelineExecutionStatus"])
    report = "\n".join(lines)
    print(report)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(f"```\n{report}\n```\n")
    sys.exit(code)


if __name__ == "__main__":
    main()
