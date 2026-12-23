#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/cnn_sv35_info_queue.sh" "${1:?Specify an available GPU index}" kind
