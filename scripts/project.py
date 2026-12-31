"""Names shared by the scripts. They match the defaults in infra/setup.yaml."""

PROJECT = "predictive-maintenance"
PIPELINE_ROLE = f"{PROJECT}-pipeline"
JOB_ROLE = f"{PROJECT}-jobs"
SERVING_ROLE = f"{PROJECT}-serving"


def role_arn(account: str, name: str) -> str:
    return f"arn:aws:iam::{account}:role/{name}"


def repository(account: str, region: str) -> str:
    return f"{account}.dkr.ecr.{region}.amazonaws.com/{PROJECT}"
