#!/usr/bin/env sh
set -eu
sed -i "s/deb.debian.org/${APT_MIRROR:-deb.debian.org}/g" /etc/apt/sources.list.d/debian.sources
apt-get update -o APT::Update::Error-Mode=any -o Acquire::ForceIPv4=true
apt-get install -y --no-install-recommends -o Acquire::ForceIPv4=true \
    ca-certificates chromium dbus-x11 ffmpeg fonts-noto-cjk openbox \
    python3 python3-pil scrot x11-utils xauth xdotool xvfb
npm install -g "@openai/codex@${CODEX_VERSION:-0.162.1}"
cd /opt/codex-cua
npm ci --omit=dev --ignore-scripts
apt-get clean
