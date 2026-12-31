#!/usr/bin/env bash
# Build the real images, then prepare, train, evaluate and serve inside them. Then run the work order
# function in the AWS Lambda image against that model, with a simulated language model and guardrail.
# Needs Docker, not AWS.
# Adapted from scripts/smoke-containers.sh in the SageMaker AI workshop (see README.md).
set -euo pipefail
cd "$(dirname "$0")/.."

# In Git Bash on Windows, give Docker Windows-style host paths and leave container paths alone.
docker() { MSYS_NO_PATHCONV=1 command docker "$@"; }
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else printf '%s' "$1"; fi; }

scratch=$(mktemp -d)
work=$(host_path "$scratch")
raw=$(host_path "$PWD/data/raw")
container=""
network="pm-smoke-$$"
lambda_image=public.ecr.aws/lambda/python:3.12
cleanup() {
  docker rm -f "$network-app" "$network-simulator" >/dev/null 2>&1 || true
  if [[ -n "$container" ]]; then docker stop "$container" >/dev/null 2>&1 || true; fi
  docker network rm "$network" >/dev/null 2>&1 || true
  rm -rf -- "$scratch" 2>/dev/null || true
}
trap cleanup EXIT

for target in training serving; do
  docker build --platform linux/amd64 --target "$target" -t "predictive-maintenance:ci-$target" .
done

job() {
  docker run --rm --platform linux/amd64 --network none --user "$(id -u):$(id -g)" \
    -v "$raw:/raw:ro" -v "$work:/work" --entrypoint python \
    predictive-maintenance:ci-training "$@"
}
job prepare.py --input /raw/ai4i2020.csv --output-dir /work/data
job train.py --train /work/data/train --validation /work/data/validation --model-dir /work/model --model-version ci-smoke
mkdir "$scratch/archive"
tar -czf "$scratch/archive/model.tar.gz" -C "$scratch/model" .
job evaluate.py --model-dir /work/archive --test /work/data/test --output-dir /work/evaluation --fail-on-gate

docker network create "$network" >/dev/null
container=$(docker run --rm -d --platform linux/amd64 -p 127.0.0.1::8080 --network "$network" --network-alias pm-model \
  -v "$work/model:/opt/ml/model:ro" predictive-maintenance:ci-serving serve)
url="http://$(docker port "$container" 8080/tcp)"
for _ in {1..30}; do
  if curl -fsS --max-time 2 "$url/ping" >/dev/null 2>&1; then break; fi
  sleep 1
done

send() {
  curl -sS --max-time 10 -o "$scratch/response.json" -w '%{http_code}' \
    -H 'Content-Type: application/json' --data-binary "@data/synthetic/reading-$1.json" "$url/invocations"
}
test "$(send healthy)" = 200
grep -q '"at_risk": false' "$scratch/response.json"
grep -q '"model_version": "ci-smoke"' "$scratch/response.json"
test "$(send failing)" = 200
grep -q '"at_risk": true' "$scratch/response.json"
test "$(send invalid)" = 400
echo "Containers passed: prepare, train, evaluate, serve, and HTTP 400 for an invalid reading."

docker run --rm -d --platform linux/amd64 --name "$network-simulator" --network "$network" --network-alias pm-simulator \
  -v "$(host_path "$PWD/tests"):/tests:ro" -v "$(host_path "$PWD/data/synthetic/requests"):/requests:ro" -v "$work:/work" \
  --entrypoint python predictive-maintenance:ci-serving /tests/simulated_aws.py --model-url http://pm-model:8080/invocations >/dev/null
docker run --rm -d --platform linux/amd64 --name "$network-app" --network "$network" --network-alias pm-app \
  -v "$(host_path "$PWD/app"):/var/task:ro" \
  -e AWS_ACCESS_KEY_ID=testing -e AWS_SECRET_ACCESS_KEY=testing -e AWS_REGION=ap-south-1 -e AWS_DEFAULT_REGION=ap-south-1 \
  -e AWS_ENDPOINT_URL_SAGEMAKER_RUNTIME=http://pm-simulator:9000 -e AWS_ENDPOINT_URL_BEDROCK_RUNTIME=http://pm-simulator:9000 \
  -e ENDPOINT_NAME=predictive-maintenance -e GUARDRAIL_ID=simulated -e GUARDRAIL_VERSION=1 \
  -e MODEL_ID=global.anthropic.claude-haiku-4-5-20251001-v1:0 -e APP_RELEASE=ci-smoke \
  "$lambda_image" handler.lambda_handler >/dev/null
if ! docker exec "$network-simulator" python /tests/smoke_app.py /requests /work/work-orders.json; then
  docker logs "$network-app" >&2
  exit 1
fi
if docker logs "$network-app" 2>&1 | grep -E 'Nimal|EMP-1042|852341234V|077 123 4567|Grinding'; then
  echo "The function logged a technician's note." >&2
  exit 1
fi
mkdir -p build/smoke
cp "$scratch/work-orders.json" build/smoke/work-orders.json
echo "Work order function passed in the AWS Lambda image. Responses: build/smoke/work-orders.json"
