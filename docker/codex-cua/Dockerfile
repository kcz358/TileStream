ARG BASE_IMAGE=node:22-bookworm-slim@sha256:4b150b48b4116e2a22f2c39cc27025fbf4f153e2078fd3b14d159fdb5c7279da
FROM ${BASE_IMAGE}

ARG CODEX_VERSION=0.162.1
ARG APT_MIRROR=deb.debian.org
ARG PREINSTALLED=0
ENV DEBIAN_FRONTEND=noninteractive DISPLAY=:99 TZ=Asia/Shanghai \
    HOME=/home/node CODEX_HOME=/home/node/.codex

COPY package.json package-lock.json install-deps.sh /opt/codex-cua/
RUN if [ "$PREINSTALLED" = "1" ]; then codex --version && command -v xdotool; \
    else sh /opt/codex-cua/install-deps.sh; fi

COPY *.py *.mjs /opt/codex-cua/
RUN mkdir -p /workspace /artifacts /home/node/.codex \
    && chown -R node:node /workspace /artifacts /home/node
USER node
WORKDIR /workspace
ENTRYPOINT ["python3", "/opt/codex-cua/worker.py"]
