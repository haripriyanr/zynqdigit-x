#!/usr/bin/env bash
# Package the HLS IP and rebuild the Vivado block design (requires Vitis/Vivado 2026.1 on PATH).
set -euo pipefail
cd "$(dirname "$0")/.."
bash hls/package_ip.sh
vivado -mode batch -source vivado/rebuild.tcl
