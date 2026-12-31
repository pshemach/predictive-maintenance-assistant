#!/usr/bin/env bash
# Build both images, push them to ECR, and print their pinned addresses as NAME=value lines.
# Adapted from publish_image in scripts/deploy.sh of the SageMaker AI workshop (see README.md).
set -euo pipefail
cd "$(dirname "$0")/.."

version="${1:?Usage: bash scripts/publish-images.sh RELEASE_VERSION}"
if [[ ! "$version" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,100}$ ]]; then
  echo "Invalid release version." >&2
  exit 2
fi
region="${AWS_REGION:-ap-south-1}"
repository=predictive-maintenance
export AWS_PAGER=""

account=$(aws sts get-caller-identity --query Account --output text)
registry="$account.dkr.ecr.$region.amazonaws.com"
aws ecr get-login-password --region "$region" | docker login --username AWS --password-stdin "$registry" >&2

publish() {
  local target="$1" tag="$1-$version" details digest media_type
  # SageMaker needs a single-platform image in the Docker manifest format.
  docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
    --target "$target" --tag "$registry/$repository:$tag" \
    --output type=registry,oci-mediatypes=false . >&2 || return
  details=$(aws ecr describe-images --region "$region" --repository-name "$repository" \
    --image-ids "imageTag=$tag" --query 'imageDetails[0].[imageDigest,imageManifestMediaType]' --output text) || return
  IFS=$'\t' read -r digest media_type <<< "$details"
  if [[ ! "$digest" =~ ^sha256:[0-9a-f]{64}$ || "$media_type" != application/vnd.docker.distribution.manifest.v2+json ]]; then
    printf 'Unexpected image format for %s: %s\n' "$tag" "$media_type" >&2
    return 1
  fi
  printf '%s@%s\n' "$registry/$repository" "$digest"
}

training=$(publish training)
serving=$(publish serving)
printf 'TRAINING_IMAGE=%s\nSERVING_IMAGE=%s\n' "$training" "$serving"
