#!/usr/bin/env bash
set -euo pipefail

base_image=node:22-bookworm-slim@sha256:4b150b48b4116e2a22f2c39cc27025fbf4f153e2078fd3b14d159fdb5c7279da
codex_version=${CODEX_VERSION:-0.162.1}
image=${1:-codex-cua-stream-deps:${codex_version}-$(date +%Y%m%d-%H%M%S)}
container=codex-cua-stream-build-$(date +%Y%m%d-%H%M%S)-$$
here=$(cd "$(dirname "$0")" && pwd)

tar -C "$here" -cf - package.json package-lock.json install-deps.sh | \
docker run -i --name "$container" \
    -e DEBIAN_FRONTEND=noninteractive \
    -e CODEX_VERSION="$codex_version" \
    -e APT_MIRROR="${APT_MIRROR:-mirrors.cloud.tencent.com}" \
    "$base_image" sh -ec 'mkdir -p /opt/codex-cua; tar -xf - -C /opt/codex-cua; sh /opt/codex-cua/install-deps.sh'
test "$(docker inspect --format '{{.State.ExitCode}}' "$container")" = 0
docker commit "$container" "$image"
printf "Dependency image: %s\nStopped build container: %s\n" "$image" "$container"
