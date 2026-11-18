#!/usr/bin/env bash
set -euo pipefail

HOST="${1:-robobert}"
REMOTE_DIR="${2:-~/rcj-calib}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CALIB_SCRIPT="${SCRIPT_DIR}/scripts/pi_libcamera_calib.py"

if [[ ! -f "${CALIB_SCRIPT}" ]]; then
    echo "Error: ${CALIB_SCRIPT} not found." >&2
    exit 1
fi

echo "Deploying libcamera calibration script to ${HOST}:${REMOTE_DIR} ..."
ssh -o ConnectTimeout=5 "${HOST}" "mkdir -p ${REMOTE_DIR}"
scp -o ConnectTimeout=5 "${CALIB_SCRIPT}" "${HOST}:${REMOTE_DIR}/pi_libcamera_calib.py"
ssh -o ConnectTimeout=5 "${HOST}" "chmod +x ${REMOTE_DIR}/pi_libcamera_calib.py"

echo "Uploaded successfully."
echo "Run on ${HOST}:"
echo "  ssh ${HOST} 'python3 ${REMOTE_DIR}/pi_libcamera_calib.py --camera 0 --cols 9 --rows 6 --square-mm 25 --count 15 --out ${REMOTE_DIR}/fisheye_calib_cam0.json'"

if [[ "${3:-}" == "--run" ]]; then
    shift 3
    ssh -t "${HOST}" "python3 ${REMOTE_DIR}/pi_libcamera_calib.py $*"
fi
