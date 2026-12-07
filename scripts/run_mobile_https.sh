#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CERT_DIR="${HOME}/.arcuate/certs"
CERT_FILE="${CERT_DIR}/arcuate-lan.crt"
KEY_FILE="${CERT_DIR}/arcuate-lan.key"
PORT="${ARCUATE_HTTPS_PORT:-8443}"
UPSTREAM="${ARCUATE_UPSTREAM_URL:-http://127.0.0.1:8020}"

mkdir -p "${CERT_DIR}"
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || echo "127.0.0.1")"

if [[ ! -f "${CERT_FILE}" || ! -f "${KEY_FILE}" ]]; then
  echo "Generating self-signed LAN TLS certificate in ${CERT_DIR} (SAN: localhost, 127.0.0.1, ${LAN_IP})"
  openssl req -x509 -nodes -newkey rsa:2048 -days 365 \
    -keyout "${KEY_FILE}" \
    -out "${CERT_FILE}" \
    -subj "/CN=Arcuate-Call-LAN" \
    -addext "subjectAltName=DNS:localhost,IP:127.0.0.1,IP:${LAN_IP}" >/dev/null 2>&1
  chmod 600 "${KEY_FILE}"
fi

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi
echo "Arcuate Mobile HTTPS PWA Proxy listening on https://${LAN_IP}:${PORT} -> ${UPSTREAM}"
echo "On your phone/tablet, accept the self-signed certificate once to enable mic getUserMedia()."
exec "${PYTHON_BIN}" -m arcuate.mobile_https_proxy \
  --listen-host 0.0.0.0 \
  --listen-port "${PORT}" \
  --upstream "${UPSTREAM}" \
  --cert "${CERT_FILE}" \
  --key "${KEY_FILE}"
