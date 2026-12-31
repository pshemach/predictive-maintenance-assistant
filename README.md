# Predictive Maintenance and Work Order Assistant

Predicts machine failure from sensor readings and, for machines at risk, drafts a work order for a supervisor to approve.

**Status:** phase 2 of 6. The local model and release gate work. The cloud training pipeline is written and tested offline, but has **not yet run on AWS**.

## Run it locally

You need Python 3.11. These commands are for PowerShell, run from this folder.

On Windows, keep the project in a short path such as `C:\dev\`. In a deeply nested folder, scikit-learn fails to load with "The filename or extension is too long".

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt

.venv\Scripts\python ml\prepare.py --input data\raw\ai4i2020.csv --output-dir build\data
.venv\Scripts\python ml\train.py --train build\data\train --validation build\data\validation --model-dir build\model
.venv\Scripts\python ml\evaluate.py --model-dir build\model --test build\data\test --output-dir build\evaluation --fail-on-gate

.venv\Scripts\python -m pytest
```

A warning about counting physical CPU cores is harmless.

scikit-learn is pinned to 1.9.0 to match the SageMaker container (`1.9-0`), which AWS supports until July 2027.

The pipeline tests are skipped unless you also install the SageMaker SDK, which is a large download:

```powershell
.venv\Scripts\python -m pip install -r requirements-pipeline.txt
```

## Release gate

A model is registered only if it passes every check in [`ml/gate.json`](ml/gate.json) on the test data. Accuracy is reported but not used, because a model that never predicts a failure is still about 97% accurate.

| Check | Minimum | Cross-validated baseline, mean (lowest) | Test result |
|---|---|---|---|
| Recall on failures | 0.75 | 0.80 (0.73) | 0.868 |
| Precision on failures | 0.60 | 0.79 (0.71) | 0.855 |
| PR-AUC | 0.75 | 0.86 (0.81) | 0.908 |
| Failures in the test set | 50 | n/a | 68 |

The limits were set from the baseline (`ml/baseline.py`), which never reads the test data, and frozen before the test data was first scored. The project later moved from scikit-learn 1.4.2 to 1.9.0, because AWS no longer supports the older container. That meant scoring the test data a second time. The limits, features and model settings did not change.

**Limitations**
- The test set has only 68 failures, so the 95% interval for recall is 0.77 to 0.93.
- Two of the five baseline folds had recall slightly below 0.75, so an ordinary retrain can fail the gate.
- Three inputs are calculated from the readings: temperature difference, power, and wear multiplied by torque. The dataset's authors used similar quantities to generate failures, so expect weaker results on real machines.

## Failure test

`tests/test_model_release.py` puts a model that always predicts "no failure" through the same evaluation and gate code as the real model. It is over 96% accurate, detects nothing, and is rejected. `tests/test_gate.py` covers values just below each limit, and missing or invalid metrics.

Evidence: [`docs/evidence/`](docs/evidence/)

## Cloud training pipeline

`pipeline/definition.py` defines five steps in SageMaker Pipelines:

1. **Prepare** checks and splits the data.
2. **Train** fits the model and packs its serving code with it.
3. **Evaluate** scores the test data and writes `evaluation.json`.
4. **ReleaseGate** reads the decision made by `ml/gate.py`, the same file the local tests use.
5. **Register** adds the model as `PendingManualApproval`, or **RejectModel** stops the run and registers nothing.

Each registered version records its Git commit and the SHA-256 of its training data.

`.github/workflows/train.yml` tests the code and then runs the pipeline, when training code changes on `main` or when started by hand. It is skipped until the variables below exist. Its AWS role can start training but cannot approve or deploy a model.

### Set up AWS (once)

This creates billable resources when the pipeline runs. You need the AWS CLI, signed in to your account, and the GitHub CLI.

1. Create the GitHub repository, then get the owner ID and repository ID:

   ```powershell
   gh api repos/OWNER/REPO --jq '.owner.id, .id'
   ```

2. Create the AWS resources. Replace the placeholders, using the two IDs from step 1. If your account already has GitHub's OIDC provider, add `CreateGitHubOidcProvider=false`.

   ```powershell
   aws cloudformation deploy --region us-east-1 --stack-name predictive-maintenance --template-file infra/bootstrap.yaml --capabilities CAPABILITY_IAM --parameter-overrides "GitHubSubject=repo:OWNER@OWNER_ID/REPO@REPO_ID:ref:refs/heads/main" "BudgetEmail=YOUR_EMAIL"
   ```

   Repositories created before 15 July 2026 normally use the older form, `repo:OWNER/REPO:ref:refs/heads/main`.

3. Show the values that GitHub needs:

   ```powershell
   aws cloudformation describe-stacks --region us-east-1 --stack-name predictive-maintenance --query "Stacks[0].Outputs"
   ```

4. In GitHub, open **Settings > Secrets and variables > Actions > Variables** and add `PIPELINE_BUCKET`, `SAGEMAKER_ROLE_ARN` and `AWS_TRAIN_ROLE_ARN`. These are not secrets.

5. Start the **Train** workflow from the Actions tab.

To run the pipeline from your own computer instead:

```powershell
.venv\Scripts\python pipeline\run.py --bucket BUCKET_NAME --role-arn EXECUTION_ROLE_ARN
```

### Remove everything

Delete the registered model versions, empty the bucket, and then delete the pipeline and the `predictive-maintenance` stack. The stack cannot be deleted while the bucket or model group still has contents.

## Code origin

All code in this repository was written for this project with help from Claude Code. No workshop code has been reused so far.
