"""SageMaker pipeline: prepare -> train -> evaluate -> gate -> register or fail."""

from pathlib import Path

from sagemaker.core import image_uris
from sagemaker.core.model_metrics import MetricsSource, ModelMetrics
from sagemaker.core.processing import FrameworkProcessor
from sagemaker.core.shapes import (
    OutputDataConfig,
    ProcessingInput,
    ProcessingOutput,
    ProcessingS3Input,
    ProcessingS3Output,
    StoppingCondition,
)
from sagemaker.core.training.configs import Compute, InputData, SourceCode
from sagemaker.core.workflow.conditions import ConditionEquals
from sagemaker.core.workflow.execution_variables import ExecutionVariables
from sagemaker.core.workflow.functions import Join, JsonGet
from sagemaker.core.workflow.parameters import ParameterString
from sagemaker.core.workflow.properties import PropertyFile
from sagemaker.mlops.workflow.condition_step import ConditionStep
from sagemaker.mlops.workflow.fail_step import FailStep
from sagemaker.mlops.workflow.model_step import ModelStep
from sagemaker.mlops.workflow.pipeline import Pipeline
from sagemaker.mlops.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.serve.model_builder import ModelBuilder
from sagemaker.train import ModelTrainer

ML = Path(__file__).resolve().parents[1] / "ml"
SKLEARN_CONTAINER = "1.9-0"  # keep in step with scikit-learn in requirements-dev.txt
BASE = "/opt/ml/processing"
MAX_SECONDS = 1800


def _input(name, uri):
    return ProcessingInput(
        input_name=name,
        s3_input=ProcessingS3Input(
            s3_uri=uri, local_path=f"{BASE}/{name}", s3_data_type="S3Prefix", s3_input_mode="File"
        ),
    )


def _output(name, local_path, uri):
    return ProcessingOutput(
        output_name=name,
        s3_output=ProcessingS3Output(s3_uri=uri, local_path=local_path, s3_upload_mode="EndOfJob"),
    )


def build_pipeline(session, role_arn: str, bucket: str, name: str, model_group: str, instance_type: str) -> Pipeline:
    data_uri = ParameterString(name="InputDataUri")
    data_sha256 = ParameterString(name="DataSha256")
    git_commit = ParameterString(name="GitCommit")

    image = image_uris.retrieve(
        "sklearn", session.boto_region_name, version=SKLEARN_CONTAINER, image_scope="training", instance_type=instance_type
    )

    def run_path(*parts):
        """A separate S3 folder for each pipeline run."""
        return Join(on="/", values=[f"s3://{bucket}/runs", ExecutionVariables.PIPELINE_EXECUTION_ID, *parts])

    def processor(job_name):
        return FrameworkProcessor(
            image_uri=image,
            role=role_arn,
            instance_count=1,
            instance_type=instance_type,
            command=["python3"],
            base_job_name=job_name,
            code_location=f"s3://{bucket}/code",
            max_runtime_in_seconds=MAX_SECONDS,
            sagemaker_session=session,
        )

    # 1. Prepare
    prepare = ProcessingStep(
        name="Prepare",
        step_args=processor("prepare").run(
            code="prepare.py",
            source_dir=str(ML),
            inputs=[_input("raw", data_uri)],
            outputs=[
                _output(part, f"{BASE}/data/{part}", run_path("data", part)) for part in ("train", "validation", "test")
            ],
            arguments=["--input", f"{BASE}/raw/ai4i2020.csv", "--output-dir", f"{BASE}/data"],
        ),
    )

    def prepared(part):
        return prepare.properties.ProcessingOutputConfig.Outputs[part].S3Output.S3Uri

    # 2. Train
    trainer = ModelTrainer(
        training_image=image,
        source_code=SourceCode(source_dir=str(ML), entry_script="train.py"),
        compute=Compute(instance_type=instance_type, instance_count=1, volume_size_in_gb=30),
        stopping_condition=StoppingCondition(max_runtime_in_seconds=MAX_SECONDS),
        output_data_config=OutputDataConfig(s3_output_path=run_path("model")),
        base_job_name="train",
        role=role_arn,
        sagemaker_session=session,
    )
    train = TrainingStep(
        name="Train",
        step_args=trainer.train(
            input_data_config=[
                InputData(channel_name=part, data_source=prepared(part)) for part in ("train", "validation")
            ]
        ),
    )
    model_data = train.properties.ModelArtifacts.S3ModelArtifacts

    # 3. Evaluate
    report = PropertyFile(name="EvaluationReport", output_name="evaluation", path="evaluation.json")
    evaluate = ProcessingStep(
        name="Evaluate",
        step_args=processor("evaluate").run(
            code="evaluate.py",
            source_dir=str(ML),
            inputs=[_input("model", model_data), _input("test", prepared("test"))],
            outputs=[_output("evaluation", f"{BASE}/evaluation", run_path("evaluation"))],
            arguments=[
                "--model-dir", f"{BASE}/model", "--test", f"{BASE}/test", "--output-dir", f"{BASE}/evaluation",
            ],
        ),
        property_files=[report],
    )

    # 4a. Register, always waiting for a person to approve
    builder = ModelBuilder(
        image_uri=image,
        s3_model_data_url=model_data,
        env_vars={
            "SAGEMAKER_PROGRAM": "inference.py",
            "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
        },
        role_arn=role_arn,
        sagemaker_session=session,
    )
    register = ModelStep(
        name="Register",
        step_args=builder.register(
            model_package_group_name=model_group,
            approval_status="PendingManualApproval",
            content_types=["application/json"],
            response_types=["application/json"],
            inference_instances=["ml.m5.large"],
            model_metrics=ModelMetrics(
                model_statistics=MetricsSource(
                    s3_uri=run_path("evaluation", "evaluation.json"), content_type="application/json"
                )
            ),
            customer_metadata_properties={"git_commit": git_commit, "data_sha256": data_sha256},
        ),
    )

    # 4b. Stop without registering anything
    reject = FailStep(
        name="RejectModel",
        error_message=Join(
            on="",
            values=[
                f"The model did not pass the release gate. See s3://{bucket}/runs/",
                ExecutionVariables.PIPELINE_EXECUTION_ID,
                "/evaluation/evaluation.json",
            ],
        ),
    )

    gate = ConditionStep(
        name="ReleaseGate",
        conditions=[
            ConditionEquals(
                left=JsonGet(step_name=evaluate.name, property_file=report, json_path="gate.passed_number"), right=1
            )
        ],
        if_steps=[register],
        else_steps=[reject],
    )

    return Pipeline(
        name=name,
        parameters=[data_uri, data_sha256, git_commit],
        pipeline_experiment_config=None,
        steps=[prepare, train, evaluate, gate],
        sagemaker_session=session,
    )
