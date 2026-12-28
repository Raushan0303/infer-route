# The production image: one gateway process per container (python -m app.serve, app/serve.py).
# Scale by running more containers. tests/test_dockerfile.py checks this file; ops/smoke_image.sh
# builds the image and runs it (ops/deploy/compose.yml is a whole deployment on one host).
#
#   docker build --build-arg BUILD_COMMIT="$(git rev-parse HEAD)" -t inferroute .
#   docker run --stop-timeout 75 -p 8070:8070 --env-file <your settings> -v inferroute-data:/var/lib/inferroute inferroute
#
# Give the container a stop grace period (docker --stop-timeout, compose stop_grace_period,
# Kubernetes terminationGracePeriodSeconds) longer than INFERROUTE_SHUTDOWN_DRAIN_S,
# INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S and INFERROUTE_FINISHING_STREAMS_GRACE_S together
# (5 + 30 + 10 s by default), with room for ending the calls that still run (5 s) and the last steps. Docker's own default is 10 s,
# which cuts a draining gateway off with SIGKILL.

# A pinned CPython and Debian release, so two builds a month apart get the same interpreter.
# Pin the digest too where the build can look it up: --build-arg PYTHON_IMAGE=python:3.14.6-slim-trixie@sha256:...
ARG PYTHON_IMAGE=python:3.14.6-slim-trixie
FROM ${PYTHON_IMAGE}

# The gateway serves the container's network (auth_mode "open" refuses that and stops at startup,
# and so does the JSON key store: the keys live in Postgres, which every container shares).
# The files it writes go to a directory its own user owns (mount a volume there): the usage outbox
# keeps rows while Postgres is away.
ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    INFERROUTE_GATEWAY_HOST=0.0.0.0 \
    INFERROUTE_GATEWAY_PORT=8070 \
    INFERROUTE_KEY_STORE=postgres \
    INFERROUTE_USAGE_OUTBOX_PATH=/var/lib/inferroute/usage_outbox.jsonl \
    INFERROUTE_KEY_STORE_PATH=/var/lib/inferroute/keys.json

# A system user with no shell and no home, by number, so Kubernetes' runAsNonRoot can check it.
RUN groupadd --system --gid 10001 inferroute \
    && useradd --system --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin inferroute \
    && install --directory --owner=10001 --group=10001 --mode=0700 /var/lib/inferroute

WORKDIR /app

# Only the runtime lock, every file checked against its hash, wheels only (no package's build
# code runs here, and the slim image has no compiler). No test or lint tools.
COPY requirements.lock ./
RUN pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements.lock

# The application and nothing else: no tests, no .env, no server.py (the development server).
COPY app/ ./app/
# Bytecode compiled now, since the gateway's user cannot write next to the root-owned sources.
RUN python -m compileall -q app

# Which commit this is, for inferroute_build_info, the traces and the operator's health
# (app/observability/build.py). Last, so that a new commit does not rebuild the layers above.
ARG BUILD_COMMIT=
ENV INFERROUTE_BUILD_COMMIT=${BUILD_COMMIT}
LABEL org.opencontainers.image.revision=${BUILD_COMMIT}

USER 10001:10001
EXPOSE 8070

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-m", "app.serve", "--health"]

# Exec form: python is PID 1 and receives SIGTERM itself (a shell would swallow it).
STOPSIGNAL SIGTERM
CMD ["python", "-m", "app.serve"]
