#!/usr/bin/env bash
# Runs ON the EC2 instance (CI pipes it over SSH).
# Pulls the new image, swaps the container, and rolls back if the health check fails.
# Usage: bash ec2_deploy.sh <image-uri> <aws-region>
set -euo pipefail

IMAGE="$1"
REGION="$2"
NAME=churnops-api
REGISTRY="${IMAGE%%/*}"

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY"
docker pull "$IMAGE"

PREVIOUS=$(docker inspect --format '{{.Config.Image}}' "$NAME" 2>/dev/null || true)
start() { docker run -d --name "$NAME" --restart unless-stopped -p 80:8000 "$1" > /dev/null; }

docker rm -f "$NAME" > /dev/null 2>&1 || true
start "$IMAGE"

for _ in $(seq 1 30); do
  if curl -sf http://localhost/health > /dev/null; then
    echo "Deployed $IMAGE"
    docker image prune -af --filter "until=72h" > /dev/null || true
    exit 0
  fi
  sleep 2
done

echo "New container failed its health check:" >&2
docker logs --tail 50 "$NAME" >&2 || true
docker rm -f "$NAME" > /dev/null || true
if [ -n "$PREVIOUS" ]; then
  start "$PREVIOUS"
  echo "Rolled back to $PREVIOUS" >&2
fi
exit 1
