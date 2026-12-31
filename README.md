# Predictive Maintenance and Work Order Assistant

Predicts machine failure from sensor readings and, for machines at risk, drafts a work order for a supervisor to approve.

**Status:** all parts are written and tested offline, including in Docker. **Nothing has run on AWS yet**, so the real language model and guardrail have not been tried. Offline tests simulate both.

See the [architecture diagram](docs/architecture.md) and the one-page [decision note](docs/decision-note.md).

| Stage | What happens | Where |
|---|---|---|
| **Train** | GitHub builds the images. SageMaker prepares the data, trains and evaluates. | [`train.yml`](.github/workflows/train.yml), [`pipeline_definition.py`](scripts/pipeline_definition.py) |
| **Gate** | A model that misses any limit stops the run. A passing model is registered as pending. | [`gate.json`](src/gate.json), [`gate.py`](src/gate.py) |
| **Approve** | A person reviews the results and approves one version. | SageMaker Model Registry |
| **Deploy** | A separate workflow deploys that exact version and checks the live endpoint. | [`deploy.yml`](.github/workflows/deploy.yml), [`deploy_approved.py`](scripts/deploy_approved.py) |
| **Draft** | For a machine at risk, a function drafts a work order with a language model. A supervisor must approve it. | [`app/`](app/), [`deploy-app.yml`](.github/workflows/deploy-app.yml) |

| Folder | Contents |
|---|---|
| `src/` | Data preparation, training, evaluation, release gate and serving. This code runs in the containers. |
| `app/` | The work order function: masking, language model call, validation, safety checks and fallback. |
| `scripts/` | Build and test the containers, run the cloud pipeline, deploy an approved version. |
| `infra/` | CloudFormation templates for AWS. |
| `tests/`, `data/`, `docs/` | Tests, dataset and sample readings, evidence. |

## Run it locally

You need [uv](https://docs.astral.sh/uv/). These commands are for PowerShell, run from this folder. On Windows, keep the project in a short path such as `C:\dev\`. In a deeply nested folder, scikit-learn fails to load with "The filename or extension is too long".

```powershell
uv sync
uv run pytest

uv run python src/prepare.py --input data/raw/ai4i2020.csv --output-dir build/data
uv run python src/train.py --train build/data/train --validation build/data/validation --model-dir build/model
uv run python src/evaluate.py --model-dir build/model --test build/data/test --output-dir build/evaluation --fail-on-gate
```

To try the model over HTTP, start it in one terminal:

```powershell
uv run python src/serve.py serve --host 127.0.0.1 --model-dir build/model
```

Then send a reading from another:

```powershell
curl.exe -H "Content-Type: application/json" --data-binary "@data/synthetic/reading-failing.json" http://127.0.0.1:8080/invocations
```

A warning about counting physical CPU cores is harmless. After changing packages in `pyproject.toml`, run `uv lock` and the two `uv export` commands shown at the top of `requirements.txt` and `requirements-dev.txt`.

## Test the real containers with Docker

SageMaker runs the model in two containers built from the [`Dockerfile`](Dockerfile). With Docker Desktop running, this command builds both, then prepares the data, trains, evaluates and serves inside them. It then runs the work order function in the AWS Lambda image against that model, with a simulated language model and guardrail. It needs no AWS account. In PowerShell:

```powershell
& "C:\Program Files\Git\bin\bash.exe" scripts/smoke-containers.sh
```

Plain `bash` in PowerShell can open WSL instead of Git Bash and fail. On Linux or macOS, use `bash scripts/smoke-containers.sh`.

CI runs the same test on every push. The work order responses are saved in `build/smoke/work-orders.json`.

## Release gate

A model is registered only if it passes every check in [`src/gate.json`](src/gate.json) on the test data. Accuracy is reported but not used, because a model that never predicts a failure is still about 97% accurate.

| Check | Minimum | Cross-validated baseline, mean (lowest) | Test result |
|---|---|---|---|
| Recall on failures | 0.75 | 0.80 (0.73) | 0.868 |
| Precision on failures | 0.60 | 0.79 (0.71) | 0.855 |
| PR-AUC | 0.75 | 0.86 (0.81) | 0.908 |
| Failures in the test set | 50 | n/a | 68 |

The limits were set from the baseline (`src/baseline.py`), which never reads the test data, and frozen before the test data was first scored. The project later moved from scikit-learn 1.4.2 to 1.9.0, because AWS no longer supports the older container. That meant scoring the test data a second time. The limits, features and model settings did not change.

**Limitations**
- The test set has only 68 failures, so the 95% interval for recall is 0.77 to 0.93.
- Two of the five baseline folds had recall slightly below 0.75, so an ordinary retrain can fail the gate.
- Three inputs are calculated from the readings: temperature difference, power, and wear multiplied by torque. The dataset's authors used similar quantities to generate failures, so expect weaker results on real machines.

## Failure test

`tests/test_model_release.py` puts a model that always predicts "no failure" through the same evaluation and gate code as the real model. It is over 96% accurate, detects nothing, and is rejected. `tests/test_gate.py` covers values just below each limit, and missing or invalid metrics.

Evidence: [`docs/evidence/`](docs/evidence/)

## Work orders

The function takes a machine ID, six sensor readings and a technician's note. Examples are in [`data/synthetic/requests/`](data/synthetic/requests/), with fabricated personal details.

1. **Predict.** The SageMaker endpoint returns the failure risk. A healthy machine stops here.
2. **Mask.** Code replaces email addresses, phone numbers, national ID numbers and employee IDs. Bedrock Guardrails then replaces names, addresses and anything the code missed. Only that text continues.
3. **Draft.** Claude Haiku 4.5 on Amazon Bedrock returns JSON that follows [`work_order.json`](app/schemas/work_order.json). The note is passed as data, separate from the instructions.
4. **Validate.** Code checks the fields, lengths and number of steps. The machine ID and risk must match the prediction, and the priority cannot be lower than the risk requires.
5. **Check safety.** A phrase check in code and the guardrail both look for unsafe instructions, such as bypassing an interlock. Personal data in the draft is also refused.
6. **Return.** The draft has the status `PENDING_SUPERVISOR_APPROVAL`. Safety precautions are fixed text added by code, so the model cannot change them.

If any step from 2 to 5 fails, the caller still gets the prediction, with a standard work order and one of these reasons:

| Reason | Cause |
|---|---|
| `NOTE_LANGUAGE` | The note is not in Latin script, such as Sinhala or Tamil. The guardrail does not support those languages, so names could be missed. |
| `NOTE_BLOCKED` | The guardrail blocked the note, for example as an attempt to change the model's instructions |
| `MASKING_UNAVAILABLE` | The guardrail could not check the note, so the model was not called |
| `MODEL_UNAVAILABLE`, `MODEL_REFUSED`, `MODEL_CUT_OFF` | An error or timeout, a refusal, or an incomplete answer |
| `OUTPUT_INVALID`, `OUTPUT_INCONSISTENT` | The draft broke a rule in step 4 |
| `OUTPUT_UNSAFE`, `OUTPUT_PERSONAL_DATA` | The draft failed step 5. The rejected text is never returned. |
| `SAFETY_CHECK_UNAVAILABLE` | The guardrail could not check the draft |

Temporary model errors and drafts that fail step 4 are tried once more. If the prediction itself fails, the response is HTTP 503 and says to assess the machine manually.

Logs hold only the outcome, reason, counts of masked items and timing. They never hold the note or the draft.

**Limitations**
- Name detection is statistical and can miss names. This needs testing on AWS with fabricated Sri Lankan names.
- The phrase check also refuses safe wording such as "do not bypass the interlock". The result is a standard work order, not an unsafe one.
- The simulated answers in the tests are written by hand. They show how the application reacts, not how good the real drafts are.

## Set up AWS (once)

This needs an AWS account and creates billable resources. The commands are for [AWS CloudShell](https://console.aws.amazon.com/cloudshell) in **ap-south-1** (Mumbai), which already has the AWS CLI and Git, so nothing has to be installed on your computer.

The project uses Mumbai because AWS's simplified sign-up locks an account to one region, chosen from the owner's country. In another region, commands fail with "explicit deny in a service control policy". To use a different region, replace `ap-south-1` in the three workflows and in the commands below.

1. Get the code:

   ```bash
   git clone https://github.com/pshemach/predictive-maintenance-assistant.git && cd predictive-maintenance-assistant
   ```

2. Create the storage, image repository, model registry group and roles. Replace `YOUR_EMAIL` to get spending alerts.

   ```bash
   aws cloudformation deploy --stack-name predictive-maintenance-setup --template-file infra/setup.yaml \
     --capabilities CAPABILITY_NAMED_IAM --parameter-overrides \
     "GitHubSubject=repo:pshemach@115921807/predictive-maintenance-assistant@1519337249:ref:refs/heads/master" \
     "BudgetEmail=YOUR_EMAIL"
   ```

   `GitHubSubject` names the only repository and branch allowed to use the roles. If you rename the branch or fork the repository, find the new value with:

   ```bash
   gh api repos/OWNER/REPO --jq '"repo:\(.owner.login)@\(.owner.id)/\(.name)@\(.id):ref:refs/heads/\(.default_branch)"'
   ```

   If the account already has GitHub's OIDC provider, add `CreateGitHubOidcProvider=false`.

3. Show the bucket name:

   ```bash
   aws cloudformation describe-stacks --stack-name predictive-maintenance-setup --query "Stacks[0].Outputs" --output table
   ```

4. In GitHub, open **Settings > Secrets and variables > Actions** and add:

   | Kind | Name | Value |
   |---|---|---|
   | Variable | `PIPELINE_BUCKET` | The bucket name from step 3 |
   | Secret | `AWS_ACCOUNT_ID` | Your 12-digit account number. Saving it as a secret hides it in the public logs. |

5. Optional: create a Studio workspace to view the pipeline graph and approve models there.

   ```bash
   aws cloudformation deploy --stack-name predictive-maintenance-studio --template-file infra/studio.yaml \
     --capabilities CAPABILITY_IAM --parameter-overrides "ArtifactBucket=BUCKET_NAME"
   ```

6. Create the guardrail and roles for the work order function. Use the same `GitHubSubject` as in step 2.

   ```bash
   aws cloudformation deploy --stack-name predictive-maintenance-app-setup --template-file infra/app-setup.yaml \
     --capabilities CAPABILITY_NAMED_IAM --parameter-overrides \
     "GitHubSubject=repo:pshemach@115921807/predictive-maintenance-assistant@1519337249:ref:refs/heads/master" \
     "BucketName=BUCKET_NAME"
   ```

   Then send Claude Haiku 4.5 one message. The first use activates the model for the account, and the function's role is not allowed to do that. If AWS asks for use case details, fill in the form on the model's page in Amazon Bedrock first.

   ```bash
   aws bedrock-runtime converse --model-id global.anthropic.claude-haiku-4-5-20251001-v1:0 \
     --messages '[{"role":"user","content":[{"text":"hello"}]}]'
   ```

   Leave Bedrock's model invocation logging off, because it can record original notes.

Before training, check the account's SageMaker quotas. New accounts can have a quota of 0 for some machine types, and then the pipeline fails.

```bash
aws service-quotas list-service-quotas --service-code sagemaker --output table \
  --query "Quotas[?QuotaName=='ml.t3.large for training job usage' || QuotaName=='ml.t3.medium for processing job usage'].[QuotaName,Value]"
```

If a value is 0, request an increase to 1 in the Service Quotas console, or set the GitHub variables `TRAINING_INSTANCE_TYPE` and `PROCESSING_INSTANCE_TYPE` to a type that has quota.

## Train, approve and deploy

1. **Train.** Run the **Train** workflow from the Actions tab. It also runs when training code changes on the default branch. The run summary gives the registered version number.
2. **Approve.** Review `evaluation.json` in the run's `training-evidence` file, then approve the version in Studio or in CloudShell:

   ```bash
   VERSION=1
   ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
   aws sagemaker update-model-package --model-approval-status Approved \
     --model-package-arn "arn:aws:sagemaker:ap-south-1:$ACCOUNT:model-package/predictive-maintenance/$VERSION" \
     --approval-description "Reason for approving"
   ```

3. **Deploy.** Run the **Deploy** workflow with that version number. It refuses a version that is not approved. After deploying, it checks a healthy reading, a failing reading and the live model version, and confirms that an unsigned request gets HTTP 403.

4. **Deploy the work order function.** Run the **Deploy work orders** workflow. It checks that an unsigned request gets HTTP 403, a healthy machine gets no work order, and a machine at risk gets a draft with no personal data. The responses are in the run's `work-order-evidence` file.

   To show what happens when the language model fails, run it with `demo_outage` ticked. Run it again without the tick afterwards.

To send your own request from CloudShell:

```bash
URL=$(aws cloudformation describe-stacks --stack-name predictive-maintenance-app --query "Stacks[0].Outputs[0].OutputValue" --output text)
eval "$(aws configure export-credentials --format env)"
curl -s "$URL" --aws-sigv4 "aws:amz:ap-south-1:lambda" --user "$AWS_ACCESS_KEY_ID:$AWS_SECRET_ACCESS_KEY" \
  -H "x-amz-security-token: $AWS_SESSION_TOKEN" -H "Content-Type: application/json" \
  --data-binary @data/synthetic/requests/at-risk-with-personal-data.json | python3 -m json.tool
```

**To roll back,** run **Deploy** again with the last good approved version. The same checks confirm that the older version is live. Then set the faulty version to `Rejected` so it cannot be deployed again.

The default endpoint is serverless, so it has no compute charge while idle. If serverless is not available in your account, choose `Instance`, which is billed until you delete it.

## Remove everything

Run these in CloudShell when you have saved your evidence. They permanently delete the function, guardrail, endpoint, models, data and images.

```bash
aws cloudformation delete-stack --stack-name predictive-maintenance-app
aws cloudformation wait stack-delete-complete --stack-name predictive-maintenance-app
aws cloudformation delete-stack --stack-name predictive-maintenance-app-setup
aws cloudformation delete-stack --stack-name predictive-maintenance
aws cloudformation delete-stack --stack-name predictive-maintenance-studio
aws cloudformation wait stack-delete-complete --stack-name predictive-maintenance
aws cloudformation wait stack-delete-complete --stack-name predictive-maintenance-studio
aws sagemaker delete-pipeline --pipeline-name predictive-maintenance
for arn in $(aws sagemaker list-model-packages --model-package-group-name predictive-maintenance --query 'ModelPackageSummaryList[].ModelPackageArn' --output text); do
  aws sagemaker delete-model-package --model-package-name "$arn"
done
aws s3 rm "s3://BUCKET_NAME" --recursive
aws cloudformation delete-stack --stack-name predictive-maintenance-setup
```

## Reused code

The deployment approach comes from the course workshop, [SageMaker AI Signal → Insight → Action](https://github.com/rav94/sagemaker-ai-signal-to-action-workshop) (MIT licence, see [NOTICE.md](NOTICE.md)).

| Adapted from the workshop | Changed for this project |
|---|---|
| `Dockerfile`, `src/serve.py` | Sensor readings instead of text, strict input checks, readings never logged |
| `scripts/pipeline_definition.py` | A separate data preparation step, and a gate with four limits instead of one |
| `scripts/deploy_approved.py`, `deploy.yml` | Rewritten in Python with tests, deploys by version number, checks two readings and unsigned access |
| `infra/setup.yaml`, `infra/endpoint.yaml` | One setup stack, a training role for GitHub, serverless endpoint |
| `infra/studio.yaml`, `scripts/publish-images.sh`, `scripts/smoke-containers.sh` | Adjusted to this project. The container test also runs data preparation and the release gate. |

**Written for this project:** the use case, data checks, features, model, threshold choice, release gate, automated training from GitHub (`train.yml`, `scripts/run_pipeline.py`), the whole work order function (`app/`, `infra/app-setup.yaml`, `infra/app.yaml`, `scripts/deploy_app.py`, `deploy-app.yml`) and all tests.

The code and documents were written with help from Claude Code. The data source is in [`data/README.md`](data/README.md).
