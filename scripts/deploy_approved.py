"""Deploy one approved model version, then check the live endpoint.

The approval and asset checks follow scripts/deploy-approved.sh in the SageMaker AI workshop
(see README.md). Rolling back means running this again with an earlier approved version.
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, WaiterError

from project import PROJECT, SERVING_ROLE, repository, role_arn

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "infra" / "endpoint.yaml"
SAMPLES = ROOT / "data" / "synthetic"


class Blocked(Exception):
    """The requested version must not be deployed."""


def find_release(sagemaker, account: str, region: str, bucket: str, number: int) -> dict:
    """Return the exact files of an approved version, or refuse."""
    arn = f"arn:aws:sagemaker:{region}:{account}:model-package/{PROJECT}/{number}"
    package = sagemaker.describe_model_package(ModelPackageName=arn)
    approval, status = package.get("ModelApprovalStatus"), package.get("ModelPackageStatus")
    if approval != "Approved" or status != "Completed":
        raise Blocked(f"Version {number} must be Approved and Completed. It is {approval} and {status}.")

    container = package["InferenceSpecification"]["Containers"][0]
    image, model = container.get("Image", ""), container.get("ModelDataUrl", "")
    version = package.get("CustomerMetadataProperties", {}).get("release_version", "")
    if not re.fullmatch(re.escape(repository(account, region)) + r"@sha256:[0-9a-f]{64}", image):
        raise Blocked("The serving image is not a pinned image from this project's repository.")
    if not re.fullmatch(rf"s3://{re.escape(bucket)}/runs/.+/model\.tar\.gz", model):
        raise Blocked("The model file did not come from this project's pipeline.")
    if not version:
        raise Blocked("The version has no release label.")
    return {"number": number, "release": version, "image": image, "model": model}


def apply_stack(cloudformation, parameters: dict, stack: str = PROJECT, template: Path = TEMPLATE):
    """Create or update a stack and wait for it."""
    settings = {
        "StackName": stack,
        "TemplateBody": template.read_text(encoding="utf-8"),
        "Parameters": [{"ParameterKey": key, "ParameterValue": value} for key, value in parameters.items()],
    }
    try:
        status = cloudformation.describe_stacks(StackName=stack)["Stacks"][0]["StackStatus"]
    except ClientError as error:
        if "does not exist" not in str(error):
            raise
        status = None
    if status in ("ROLLBACK_COMPLETE", "ROLLBACK_FAILED", "CREATE_FAILED"):
        raise SystemExit(f"The first deployment failed ({status}). Delete the {stack} stack, then try again.")

    try:
        if status:
            cloudformation.update_stack(**settings)
        else:
            cloudformation.create_stack(**settings)
    except ClientError as error:
        if "No updates are to be performed" in str(error):
            print("This version is already deployed.")
            return
        raise
    waiter = cloudformation.get_waiter("stack_update_complete" if status else "stack_create_complete")
    try:
        waiter.wait(StackName=stack, WaiterConfig={"Delay": 15, "MaxAttempts": 120})
    except WaiterError as error:
        for event in cloudformation.describe_stack_events(StackName=stack)["StackEvents"][:30]:
            if event["ResourceStatus"].endswith("_FAILED"):
                print(f"{event['LogicalResourceId']}: {event.get('ResourceStatusReason', '')}", file=sys.stderr)
        raise SystemExit("The deployment failed. CloudFormation keeps or restores the previous version.") from error


def unsigned_status(region: str) -> int:
    """Send a request without AWS credentials and return the HTTP status."""
    request = urllib.request.Request(
        f"https://runtime.sagemaker.{region}.amazonaws.com/endpoints/{PROJECT}/invocations",
        data=(SAMPLES / "reading-healthy.json").read_bytes(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def verify(runtime, release: str, region: str) -> dict:
    """Check two known readings, the live model version, and that unsigned requests are refused."""
    results = {}
    for name, expected in (("healthy", False), ("failing", True)):
        response = runtime.invoke_endpoint(
            EndpointName=PROJECT,
            ContentType="application/json",
            Body=(SAMPLES / f"reading-{name}.json").read_bytes(),
        )
        result = json.loads(response["Body"].read())
        if result.get("model_version") != release:
            raise SystemExit(f"Expected release {release}, but the endpoint returned {result.get('model_version')}.")
        if result.get("at_risk") is not expected:
            raise SystemExit(f"The {name} reading returned at_risk={result.get('at_risk')}.")
        results[name] = result
    status = unsigned_status(region)
    if status != 403:
        raise SystemExit(f"An unsigned request returned HTTP {status} instead of 403.")
    return {**results, "unsigned_request_status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-version", type=int, required=True, help="Version number in the model registry")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--region", default="ap-south-1")
    parser.add_argument("--serving-mode", choices=["Serverless", "Instance"], default="Serverless")
    parser.add_argument("--output-dir", default="build/deployment")
    args = parser.parse_args()

    session = boto3.Session(region_name=args.region)
    account = session.client("sts").get_caller_identity()["Account"]
    try:
        release = find_release(session.client("sagemaker"), account, args.region, args.bucket, args.model_version)
    except Blocked as error:
        print(f"Deployment blocked. {error}", file=sys.stderr)
        sys.exit(3)
    print(f"Deploying version {release['number']} ({release['release']})", flush=True)

    apply_stack(
        session.client("cloudformation"),
        {
            "ImageUri": release["image"],
            "ModelDataUrl": release["model"],
            "ServingRoleArn": role_arn(account, SERVING_ROLE),
            "ServingMode": args.serving_mode,
        },
    )
    # The first request to a serverless endpoint can take up to a minute.
    runtime = session.client("sagemaker-runtime", config=Config(read_timeout=70, retries={"total_max_attempts": 3}))
    report = {
        "registry_version": release["number"],
        "release": release["release"],
        "serving_mode": args.serving_mode,
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **verify(runtime, release["release"], args.region),
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "deployment.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
