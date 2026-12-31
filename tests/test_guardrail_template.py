"""cfn-lint does not check Bedrock's text limits, so compare the guardrail with the limits in the AWS SDK."""

import re
from pathlib import Path

import boto3
import pytest
from cfnlint.decode import cfn_yaml

TEMPLATE = Path(__file__).parents[1] / "infra" / "app-setup.yaml"


def problems(value, shape, path=""):
    limits = shape.metadata
    if isinstance(value, dict) and any(key.startswith("Fn::") or key == "Ref" for key in value):
        return []  # filled in by CloudFormation
    if shape.type_name == "structure":
        found = []
        for key, item in value.items():
            name = key[0].lower() + key[1:]
            if name not in shape.members:
                found.append(f"{path}.{key} is not a guardrail setting")
            else:
                found += problems(item, shape.members[name], f"{path}.{key}")
        return found
    if shape.type_name == "list":
        found = [text for n, item in enumerate(value) for text in problems(item, shape.member, f"{path}[{n}]")]
        return found + ([f"{path} has {len(value)} items"] if len(value) > limits.get("max", len(value)) else [])
    if shape.type_name == "string":
        found = []
        if not limits.get("min", 0) <= len(value) <= limits.get("max", len(value)):
            found.append(f"{path} has {len(value)} characters, limit {limits['max']}")
        if "pattern" in limits and not re.fullmatch(limits["pattern"], value):
            found.append(f"{path} has characters that are not allowed")
        if shape.enum and value not in shape.enum:
            found.append(f"{path} has the unknown value {value}")
        return found
    return []


@pytest.fixture(scope="module")
def request_shape():
    model = boto3.client("bedrock", region_name="ap-south-1").meta.service_model
    return model.operation_model("CreateGuardrail").input_shape


def guardrail():
    return cfn_yaml.load(str(TEMPLATE))["Resources"]["Guardrail"]["Properties"]


def test_guardrail_is_within_the_service_limits(request_shape):
    assert problems(guardrail(), request_shape) == []


def test_a_definition_that_is_too_long_is_found(request_shape):
    settings = guardrail()
    settings["TopicPolicyConfig"]["TopicsConfig"][0]["Definition"] = "x" * 201
    assert problems(settings, request_shape) == [".TopicPolicyConfig.TopicsConfig[0].Definition has 201 characters, limit 200"]


def test_personal_data_is_masked_in_notes_and_drafts():
    """With only the general action set, the live guardrail masked nothing."""
    for entity in guardrail()["SensitiveInformationPolicyConfig"]["PiiEntitiesConfig"]:
        assert entity["InputEnabled"] is True and entity["OutputEnabled"] is True
        assert entity["InputAction"] == entity["OutputAction"] == "ANONYMIZE"
