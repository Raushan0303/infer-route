#!/usr/bin/env bash
# Install promtool (Prometheus 3.5.0, the LTS release) for CI, checked against its published SHA-256.
#
#   ci/install_promtool.sh <folder>    # promtool lands in <folder>/promtool
#
# The alert rules' unit tests (ops/prometheus/alerts.test.yml) run with it, in CI's lint job and,
# through tests/observability/test_alert_rules.py, in the test job.
set -euo pipefail

VERSION=3.5.0
SHA256_LINUX_AMD64=e811827af26d822afb09a4f28314f61b618b12cff5369835a67f674d8b46f39a
folder="${1:?usage: ci/install_promtool.sh <folder>}"
name="prometheus-$VERSION.linux-amd64"

mkdir -p "$folder"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
curl --fail --silent --show-error --location --retry 3 -o "$work/$name.tar.gz" \
    "https://github.com/prometheus/prometheus/releases/download/v$VERSION/$name.tar.gz"
echo "$SHA256_LINUX_AMD64  $work/$name.tar.gz" | sha256sum --check --strict
tar -xzf "$work/$name.tar.gz" -C "$work" "$name/promtool"
install -m 0755 "$work/$name/promtool" "$folder/promtool"
"$folder/promtool" --version
