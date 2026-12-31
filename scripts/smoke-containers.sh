#!/usr/bin/env bash
# Build the real images, then prepare, train, evaluate and serve inside them. Needs Docker, not AWS.
# Adapted from scripts/smoke-containers.sh in the SageMaker AI workshop (see NOTICE.md).
set -euo pipefail
cd "$(dirname "$0")/.."

# In Git Bash on Windows, give Docker Windows-style host paths and leave container paths alone.
docker() { MSYS_NO_PATHCONV=1 command docker "$@"; }
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else printf '%s' "$1"; fi; }

scratch=$(mktemp -d)
work=$(host_path "$scratch")
raw=$(host_path "$PWD/data/raw")
container=""
cleanup() {
  if [[ -n "$container" ]]; then docker stop "$container" >/dev/null 2>&1 || true; fi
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

container=$(docker run --rm -d --platform linux/amd64 -p 127.0.0.1::8080 \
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
