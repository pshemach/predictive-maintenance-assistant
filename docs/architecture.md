# Architecture

This page shows how my system works, from training the model to giving a work order to the supervisor. Everything runs on AWS in the `ap-south-1` (Mumbai) region, because my AWS account can only use this region for these services. Only the language model is different. AWS can process those requests in other regions, so I mask the personal data before I call it.

## Diagram

```mermaid
flowchart TB
  subgraph TRAIN["1. Train (train.yml)"]
    direction LR
    A[GitHub Actions] --> B[Build Docker images<br/>and push to ECR]
    B --> C[SageMaker Pipeline<br/>prepare, train, evaluate]
    C --> D{Release gate}
    D -- fail --> E[Run stops<br/>nothing registered]
    D -- pass --> F[Model Registry<br/>pending approval]
  end

  subgraph DEPLOY["2. Approve and deploy (deploy.yml)"]
    direction LR
    G[I review and<br/>approve a version] --> H[GitHub Actions checks<br/>it is approved]
    H --> I[SageMaker<br/>serverless endpoint]
  end

  subgraph USE["3. Use (Lambda function)"]
    direction LR
    J[Technician<br/>signed request] --> K[Get failure<br/>prediction]
    K -- healthy --> L[Return<br/>prediction only]
    K -- at risk --> M[Mask personal data<br/>code + Guardrails]
    M --> N[Haiku 4.5<br/>on Bedrock]
    N --> O[Validate and<br/>safety check]
    O --> P[Draft work order<br/>supervisor approves]
    M -. problem .-> Q[Standard<br/>work order]
    N -. problem .-> Q
    O -. problem .-> Q
    Q --> P
  end

  TRAIN == registered model ==> DEPLOY
  DEPLOY == live endpoint ==> USE
```

## How it works

**1. Train.** When I start the Train workflow, GitHub builds two Docker images, one for training and one for serving. Then it starts a SageMaker pipeline. The pipeline splits the data, trains the model and tests it. If the model misses any limit in `src/gate.json`, the pipeline stops and nothing is registered. If it passes, it goes to the Model Registry, but it still waits for approval.

**2. Approve and deploy.** I look at the test results and approve the version by hand. Deployment is a separate workflow. I give it a version number. If that version is not approved, it does not deploy. After deployment it sends two known readings to the endpoint, checks that the correct model version is live, and checks that a request without a signature is rejected.

**3. Use.** The technician sends the machine readings and a short note. If the machine is healthy, only the prediction is returned. If the machine is at risk, the system removes personal data from the note and asks the language model for a draft work order. The draft is checked before anyone sees it. A supervisor must always approve it.

If something goes wrong with the masking, the language model or the checks, the user still gets the failure alert with a standard work order. If the prediction itself fails, the system returns an error and says to check the machine manually.

## Main parts

| Part | What I use it for | Where in the repository |
|---|---|---|
| GitHub Actions | Tests, training and deployment | `.github/workflows/` |
| Amazon ECR | Keeps the Docker images | `Dockerfile`, `infra/setup.yaml` |
| SageMaker Pipelines | Prepares data, trains and evaluates | `scripts/pipeline_definition.py` |
| SageMaker Model Registry | Keeps model versions and approval status | `infra/setup.yaml` |
| SageMaker endpoint | Gives predictions | `infra/endpoint.yaml` |
| AWS Lambda | Runs the work order steps | `app/`, `infra/app.yaml` |
| Bedrock Guardrails | Masks personal data that my code missed and blocks unsafe text | `infra/app-setup.yaml` |
| Haiku 4.5 on Bedrock | Writes the draft | `app/fm_client.py` |

## Access

- GitHub does not store any AWS keys. It gets a short-lived login from AWS for each run.
- Training, model deployment and application deployment each use a different role. The training role cannot approve or deploy a model.
- The Lambda function can call only one endpoint, one guardrail and one language model.
- Both the endpoint and the function URL accept only signed AWS requests.
