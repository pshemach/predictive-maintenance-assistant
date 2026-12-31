"""SageMaker pipeline definition: prepare -> train -> evaluate -> gate -> register or reject.

Written directly in the SageMaker Pipelines JSON format, so no SageMaker SDK is needed.
Structure adapted from scripts/pipeline-definition.py in the SageMaker AI workshop (see NOTICE.md).
"""

BASE = "/opt/ml/processing"
PROGRAM = "/opt/program"
MAX_SECONDS = 900


def _run_path(bucket, *parts):
    """A separate S3 folder for each pipeline run."""
    return {
        "Std:Join": {"On": "/", "Values": [f"s3://{bucket}/runs", {"Get": "Execution.PipelineExecutionId"}, *parts]}
    }


def _input(name, uri):
    return {
        "InputName": name,
        "S3Input": {
            "S3Uri": uri,
            "LocalPath": f"{BASE}/{name}",
            "S3DataType": "S3Prefix",
            "S3InputMode": "File",
            "S3DataDistributionType": "FullyReplicated",
        },
    }


def _output(name, local_path, uri):
    return {"OutputName": name, "S3Output": {"S3Uri": uri, "LocalPath": local_path, "S3UploadMode": "EndOfJob"}}


def build_definition(
    *, bucket, data_uri, data_sha256, training_image, serving_image, job_role, model_group, version, git_commit,
    training_instance="ml.t3.large", processing_instance="ml.t3.medium", serving_instance="ml.t2.medium",
) -> dict:
    def processing(name, script, arguments, inputs, outputs, **extra):
        return {
            "Name": name,
            "Type": "Processing",
            "Arguments": {
                "RoleArn": job_role,
                "AppSpecification": {
                    "ImageUri": training_image,
                    "ContainerEntrypoint": ["python", f"{PROGRAM}/{script}"],
                    "ContainerArguments": arguments,
                },
                "ProcessingInputs": inputs,
                "ProcessingOutputConfig": {"Outputs": outputs},
                "ProcessingResources": {
                    "ClusterConfig": {"InstanceCount": 1, "InstanceType": processing_instance, "VolumeSizeInGB": 10}
                },
                "NetworkConfig": {"EnableNetworkIsolation": True},
                "StoppingCondition": {"MaxRuntimeInSeconds": MAX_SECONDS},
            },
            **extra,
        }

    def prepared(part):
        return {"Get": f"Steps.Prepare.ProcessingOutputConfig.Outputs['{part}'].S3Output.S3Uri"}

    model_uri = {"Get": "Steps.Train.ModelArtifacts.S3ModelArtifacts"}

    prepare = processing(
        "Prepare",
        "prepare.py",
        ["--input", f"{BASE}/raw/ai4i2020.csv", "--output-dir", f"{BASE}/data"],
        [_input("raw", data_uri)],
        [_output(p, f"{BASE}/data/{p}", _run_path(bucket, "data", p)) for p in ("train", "validation", "test")],
    )

    train = {
        "Name": "Train",
        "Type": "Training",
        "Arguments": {
            "RoleArn": job_role,
            "AlgorithmSpecification": {
                "TrainingImage": training_image,
                "TrainingInputMode": "File",
                "ContainerEntrypoint": ["python", f"{PROGRAM}/train.py"],
                "ContainerArguments": [
                    "--train", "/opt/ml/input/data/train",
                    "--validation", "/opt/ml/input/data/validation",
                    "--model-dir", "/opt/ml/model",
                    "--model-version", version,
                ],
            },
            "InputDataConfig": [
                {
                    "ChannelName": part,
                    "DataSource": {
                        "S3DataSource": {
                            "S3DataType": "S3Prefix",
                            "S3Uri": prepared(part),
                            "S3DataDistributionType": "FullyReplicated",
                        }
                    },
                }
                for part in ("train", "validation")
            ],
            "OutputDataConfig": {"S3OutputPath": _run_path(bucket, "model")},
            "ResourceConfig": {"InstanceType": training_instance, "InstanceCount": 1, "VolumeSizeInGB": 10},
            "StoppingCondition": {"MaxRuntimeInSeconds": MAX_SECONDS},
            "EnableNetworkIsolation": True,
        },
    }

    evaluate = processing(
        "Evaluate",
        "evaluate.py",
        ["--model-dir", f"{BASE}/model", "--test", f"{BASE}/test", "--output-dir", f"{BASE}/evaluation"],
        [_input("model", model_uri), _input("test", prepared("test"))],
        [_output("evaluation", f"{BASE}/evaluation", _run_path(bucket, "evaluation"))],
        PropertyFiles=[
            {"PropertyFileName": "EvaluationReport", "OutputName": "evaluation", "FilePath": "evaluation.json"}
        ],
    )

    register = {
        "Name": "Register",
        "Type": "RegisterModel",
        "Arguments": {
            "ModelPackageGroupName": model_group,
            "ModelPackageDescription": f"Machine failure classifier {version}",
            "ModelApprovalStatus": "PendingManualApproval",  # a person decides; never change this to Approved
            "SkipModelValidation": "All",
            "CustomerMetadataProperties": {
                "release_version": version,
                "git_commit": git_commit,
                "data_sha256": data_sha256,
            },
            "InferenceSpecification": {
                "Containers": [{"Image": serving_image, "ModelDataUrl": model_uri}],
                "SupportedContentTypes": ["application/json"],
                "SupportedResponseMIMETypes": ["application/json"],
                "SupportedRealtimeInferenceInstanceTypes": [serving_instance],
            },
            "ModelMetrics": {
                "ModelQuality": {
                    "Statistics": {
                        "ContentType": "application/json",
                        "S3Uri": _run_path(bucket, "evaluation", "evaluation.json"),
                    }
                }
            },
        },
    }

    # src/gate.py makes the decision and writes 1 or 0. The local tests use the same file.
    gate = {
        "Name": "ReleaseGate",
        "Type": "Condition",
        "Arguments": {
            "Conditions": [
                {
                    "Type": "Equals",
                    "LeftValue": {
                        "Std:JsonGet": {
                            "PropertyFile": {"Get": "Steps.Evaluate.PropertyFiles.EvaluationReport"},
                            "Path": "gate.passed_number",
                        }
                    },
                    "RightValue": 1,
                }
            ],
            "IfSteps": [register],
            "ElseSteps": [
                {
                    "Name": "RejectModel",
                    "Type": "Fail",
                    "Arguments": {
                        "ErrorMessage": "The model did not pass the release gate. The reasons are in evaluation.json."
                    },
                }
            ],
        },
    }

    return {"Version": "2020-12-01", "Parameters": [], "Steps": [prepare, train, evaluate, gate]}
