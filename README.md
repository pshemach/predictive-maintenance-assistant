# Predictive Maintenance and Work Order Assistant

This is my project for the Applied AI Deployment assessment. It takes the sensor readings of a factory machine and predicts if the machine may fail. If the machine is at risk, it also writes a draft work order. A supervisor must approve it.

**Status:** I tested all parts on my computer, also in Docker. In these tests the language model and guardrail are simulated. All parts have also run on AWS. The [results from AWS](#results-from-aws) are below.

The [architecture diagram](docs/architecture.md) shows how it works, and my one-page [decision note](docs/decision-note.md) explains my choices.

| Stage | What happens | Where |
|---|---|---|
| **Train** | GitHub builds the Docker images. SageMaker prepares the data, trains the model and tests it. | [`train.yml`](.github/workflows/train.yml), [`pipeline_definition.py`](scripts/pipeline_definition.py) |
| **Gate** | If the model misses any limit, the run stops. If it passes, it is registered and waits for approval. | [`gate.json`](src/gate.json), [`gate.py`](src/gate.py) |
| **Approve** | I check the results and approve one version. | SageMaker Model Registry |
| **Deploy** | A separate workflow deploys that version and checks that it works. | [`deploy.yml`](.github/workflows/deploy.yml), [`deploy_approved.py`](scripts/deploy_approved.py) |
| **Draft** | If a machine is at risk, a function uses a language model to write a draft work order. A supervisor must approve it. | [`app/`](app/), [`deploy-app.yml`](.github/workflows/deploy-app.yml) |

| Folder | Contents |
|---|---|
| `src/` | Code to prepare data, train, test and serve the model. It runs inside the containers. |
| `app/` | The work order function: masking, calling the language model, checking the draft and the standard work order. |
| `scripts/` | Scripts to build and test the containers, run the pipeline and deploy. |
| `infra/` | CloudFormation templates for AWS. |
| `tests/`, `data/`, `docs/` | Tests, dataset, sample readings and evidence. |

## Run it locally

You need [uv](https://docs.astral.sh/uv/). Run these commands in PowerShell from this folder. On Windows, keep the project in a short path such as `C:\dev\`. When I kept it in a long folder path, scikit-learn did not load and gave the error "The filename or extension is too long".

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

You may see a warning about counting physical CPU cores. You can ignore it. After changing packages in `pyproject.toml`, run `uv lock` and the two `uv export` commands shown at the top of `requirements.txt` and `requirements-dev.txt`.

## Test the real containers with Docker

SageMaker runs the model in two containers built from the [`Dockerfile`](Dockerfile). Start Docker Desktop and run the command below in PowerShell. It builds both containers, and then prepares the data, trains, evaluates and serves the model inside them. After that, it runs the work order function in the AWS Lambda image, with a simulated language model and guardrail. You do not need an AWS account for this.

```powershell
& "C:\Program Files\Git\bin\bash.exe" scripts/smoke-containers.sh
```

If you type only `bash` in PowerShell, it can open WSL instead of Git Bash and fail. On Linux or macOS, use `bash scripts/smoke-containers.sh`.

GitHub runs the same test on every push. You can see the work order responses in `build/smoke/work-orders.json`.

## Release gate

A model is registered only if it passes every check in [`src/gate.json`](src/gate.json) on the test data. I show the accuracy, but I do not use it to decide. Most machines do not fail, so a model that always says "no failure" is still about 97% accurate.

| Check | Minimum | Cross-validated baseline, mean (lowest) | Test result |
|---|---|---|---|
| Recall on failures | 0.75 | 0.80 (0.73) | 0.868 |
| Precision on failures | 0.60 | 0.79 (0.71) | 0.855 |
| PR-AUC | 0.75 | 0.86 (0.81) | 0.908 |
| Failures in the test set | 50 | n/a | 68 |

I got the limits from the baseline (`src/baseline.py`). It does not use the test data. I fixed the limits first, and only then I scored the test data. Later I had to change scikit-learn from 1.4.2 to 1.9.0, because AWS does not support the old container now. So I scored the test data a second time. I did not change the limits, features or model settings.

**Limitations**
- The test set has only 68 failures, so the real recall can be between 0.77 and 0.93 (95% interval).
- In the baseline, two of the five folds had recall a little below 0.75. So the gate can also reject a normal model when I train again.
- I calculate three more inputs from the readings: temperature difference, power, and tool wear multiplied by torque. The people who made this dataset used similar values to create the failures. So the results may be weaker on real machines.

## Failure test

`tests/test_model_release.py` tests a bad model that always says "no failure". It uses the same evaluation and gate code as the real model. The bad model is over 96% accurate, but it does not find any failure, so the gate rejects it. `tests/test_gate.py` checks scores just below each limit, and also missing or wrong scores.

The results are in [`docs/evidence/`](docs/evidence/).

## Work orders

The function takes a machine ID, six sensor readings and a technician's note. There are examples in [`data/synthetic/requests/`](data/synthetic/requests/). All personal details in them are made up.

1. **Predict.** The SageMaker endpoint gives the failure risk. If the machine is healthy, it stops here.
2. **Mask.** My code hides email addresses, phone numbers, NIC numbers, employee IDs and names. Then Bedrock Guardrails hides addresses and other details that my code missed. Only this masked note goes to the next step.
3. **Draft.** Haiku 4.5 on Amazon Bedrock writes the draft as JSON, in the format of [`work_order.json`](app/schemas/work_order.json). I send the note as data, separate from the instructions.
4. **Validate.** My code checks the fields, the text length and the number of steps. The machine ID must match the request and the risk must match the prediction. The priority cannot be too low for that risk.
5. **Check safety.** My code and the guardrail both look for unsafe advice, such as bypassing an interlock. If the draft has personal data, it is also rejected.
6. **Return.** The draft goes back with the status `PENDING_SUPERVISOR_APPROVAL`. My code adds the safety precautions as fixed text, so the model cannot change them.

If step 2, 3, 4 or 5 fails, the user still gets the prediction. They also get a standard work order and one of these reasons:

| Reason | Cause |
|---|---|
| `NOTE_LANGUAGE` | The note is not in English letters, for example it is in Sinhala or Tamil. The guardrail does not support these languages, so it can miss names. |
| `NOTE_BLOCKED` | The guardrail blocked the note, for example because it tried to change the instructions of the model |
| `MASKING_UNAVAILABLE` | The guardrail could not check the note, so the model was not called |
| `MODEL_UNAVAILABLE`, `MODEL_REFUSED`, `MODEL_CUT_OFF` | The model gave an error or was too slow, refused to answer, or did not finish the answer |
| `OUTPUT_INVALID`, `OUTPUT_INCONSISTENT` | The draft did not pass step 4 |
| `OUTPUT_UNSAFE`, `OUTPUT_PERSONAL_DATA` | The draft did not pass step 5. The user never sees the rejected text. |
| `SAFETY_CHECK_UNAVAILABLE` | The guardrail could not check the draft |

If the model has a temporary error, or the draft does not pass step 4, the function tries one more time. If the prediction fails, it does not guess. It returns HTTP 503 and says to check the machine manually.

I do not save the note or the draft in the logs. The logs have only details like the result, the reason, the number of masked items and the time taken.

**Limitations**
- Some names can still be missed, for example a name in capital letters. My code can also hide a normal word that looks like a name.
- The phrase check also refuses safe sentences such as "do not bypass the interlock". In that case the user gets the standard work order, so it is still safe.
- The simulated answers in the tests are written by hand. They show how my application reacts, but they do not show how good the real drafts are.

## Set up AWS (once)

You need an AWS account, and these steps create resources that can cost money. Run the commands in [AWS CloudShell](https://console.aws.amazon.com/cloudshell) in **ap-south-1** (Mumbai), because it already has the AWS CLI and Git, so you do not need to install anything.

I use Mumbai because my new AWS account is locked to that region. AWS chooses it from the owner's country. In another region, my commands failed with "explicit deny in a service control policy". To use a different region, replace `ap-south-1` in the three workflows and in the commands below.

1. Get the code:

   ```bash
   git clone https://github.com/pshemach/predictive-maintenance-assistant.git && cd predictive-maintenance-assistant
   ```

2. Create the S3 bucket, image repository, model registry group and roles. Put your email in place of `YOUR_EMAIL` to get an alert about the cost.

   ```bash
   aws cloudformation deploy --stack-name predictive-maintenance-setup --template-file infra/setup.yaml \
     --capabilities CAPABILITY_NAMED_IAM --parameter-overrides \
     "GitHubSubject=repo:pshemach@115921807/predictive-maintenance-assistant@1519337249:ref:refs/heads/master" \
     "BudgetEmail=YOUR_EMAIL"
   ```

   `GitHubSubject` is the only repository and branch that can use these roles. If you rename the branch or fork the repository, get the new value with this command:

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

   Then send Haiku 4.5 one message. The first message activates the model for your account. The function cannot do this, because its role does not have that permission. If AWS asks for use case details, first fill in the form on the page of the model in Amazon Bedrock.

   ```bash
   aws bedrock-runtime converse --model-id global.anthropic.claude-haiku-4-5-20251001-v1:0 \
     --messages '[{"role":"user","content":[{"text":"hello"}]}]'
   ```

   Keep model invocation logging off in Bedrock, because it can save the original notes.

Before training, check the SageMaker quotas of your account. A new account can have a quota of 0 for some machine types, and then the pipeline fails.

```bash
aws service-quotas list-service-quotas --service-code sagemaker --output table \
  --query "Quotas[?QuotaName=='ml.t3.large for training job usage' || QuotaName=='ml.t3.medium for processing job usage'].[QuotaName,Value]"
```

If a value is 0, request an increase to 1 in the Service Quotas console, or set the GitHub variables `TRAINING_INSTANCE_TYPE` and `PROCESSING_INSTANCE_TYPE` to a type that has quota. My account had 0 for `ml.t3.large`, so I set `TRAINING_INSTANCE_TYPE` to `ml.g6.xlarge`. The model does not use its GPU.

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

3. **Deploy.** Run the **Deploy** workflow with that version number. If the version is not approved, it does not deploy. After deploying, it sends one healthy reading and one failing reading, and checks the live model version. It also checks that a request without a signature gets HTTP 403.

4. **Deploy the work order function.** Run the **Deploy work orders** workflow. It checks three things. A request without a signature gets HTTP 403, a healthy machine gets no work order, and a machine at risk gets a draft without personal data. The responses are in the run's `work-order-evidence` file.

   To show what happens when the language model fails, run it with `demo_outage` ticked. Run it again without the tick afterwards.

To send your own request from CloudShell:

```bash
URL=$(aws cloudformation describe-stacks --stack-name predictive-maintenance-app --query "Stacks[0].Outputs[0].OutputValue" --output text)
eval "$(aws configure export-credentials --format env)"
curl -s "$URL" --aws-sigv4 "aws:amz:ap-south-1:lambda" --user "$AWS_ACCESS_KEY_ID:$AWS_SECRET_ACCESS_KEY" \
  -H "x-amz-security-token: $AWS_SESSION_TOKEN" -H "Content-Type: application/json" \
  --data-binary @data/synthetic/requests/at-risk-with-personal-data.json | python3 -m json.tool
```

**To roll back,** run **Deploy** again with the last good approved version. The same checks show that the old version is live. Then set the bad version to `Rejected`, so nobody can deploy it again.

The default endpoint is serverless, so there is no compute cost when nobody uses it. If your account does not have serverless, choose `Instance`. Then you pay until you delete it.

## Results from AWS

These are the results of my real runs on AWS. All personal details in them are made up.

| What I tested | Result | Evidence |
|---|---|---|
| Train and gate | Version 1 passed all four limits and was registered | [Summary](docs/evidence/aws-train-v1-summary.txt), [scores](docs/evidence/aws-train-v1-evaluation.json), [run](https://github.com/pshemach/predictive-maintenance-assistant/actions/runs/52977782047) |
| Bad model (on my computer) | The gate rejected it | [Result](docs/evidence/phase1-rejected-model.json) |
| Deploy the approved version | The correct version is live, and an unsigned request got HTTP 403 | [Result](docs/evidence/aws-deploy-v1.json), [run](https://github.com/pshemach/predictive-maintenance-assistant/actions/runs/52979627626) |
| Work order | A machine at risk got a draft, with all personal details masked | [Response](docs/evidence/aws-work-order.json), [run](https://github.com/pshemach/predictive-maintenance-assistant/actions/runs/52984019063) |
| Language model not available | The user still got the alert and the standard work order | [Response](docs/evidence/aws-work-order-outage.json), [run](https://github.com/pshemach/predictive-maintenance-assistant/actions/runs/52984842088) |
| Guardrail | It masked nothing before my fix. After the fix it masked the email and the name. | [Test](docs/evidence/aws-guardrail-test.txt) |

My first work order run on AWS failed, because a made-up name was not masked. I had not switched on masking for input in the guardrail. I fixed that, and I also added name masking to my code.

## Remove everything

Save your evidence first, and then run these commands in CloudShell. They permanently delete the function, guardrail, endpoint, models, data and images.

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

I built the deployment part on the code from our course workshop, [SageMaker AI Signal → Insight → Action](https://github.com/rav94/sagemaker-ai-signal-to-action-workshop) (MIT licence, Copyright (c) 2026 Ravindu Fernando).

| Taken from the workshop | What is different in my project |
|---|---|
| `Dockerfile`, `src/serve.py` | Sensor readings instead of text, strict input checks, readings never logged |
| `scripts/pipeline_definition.py` | A separate data preparation step, and a gate with four limits instead of one |
| `scripts/deploy_approved.py`, `deploy.yml` | Rewritten in Python with tests, deploys by version number, checks two readings and unsigned access |
| `infra/setup.yaml`, `infra/endpoint.yaml` | One setup stack, a training role for GitHub, serverless endpoint |
| `infra/studio.yaml`, `scripts/publish-images.sh`, `scripts/smoke-containers.sh` | Adjusted to this project. The container test also runs data preparation and the release gate. |

**New in this project:** the use case, data checks, features, model, threshold choice, release gate, automated training from GitHub (`train.yml`, `scripts/run_pipeline.py`), the whole work order function (`app/`, `infra/app-setup.yaml`, `infra/app.yaml`, `scripts/deploy_app.py`, `deploy-app.yml`) and all tests.

The data source is in [`data/README.md`](data/README.md).
