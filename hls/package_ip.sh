#!/usr/bin/env bash
# Synthesise and package the shipped ZynqDigit-X HLS kernel as a Vivado IP repository.
# Requires Vitis HLS 2026.1 on PATH (source <Vitis>/settings64.sh first).
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v v++ >/dev/null || ! command -v vitis-run >/dev/null; then
    echo "v++/vitis-run not on PATH; source the Vitis settings64.sh first" >&2
    exit 1
fi
rm -rf build
v++ -c --mode hls --config hls_config.cfg --work_dir build
vitis-run --mode hls --package --config hls_config.cfg --work_dir build
echo "IP repository: $(pwd)/build/hls/impl/ip"
