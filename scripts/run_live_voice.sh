#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NO_TORCH_COMPILE=1

CONFIG_ARGS=()
HAS_CONFIG_FLAG=false
HAS_EAR_CHART_FLAG=false
HAS_SLOT_CHART_FLAG=false
for arg in "$@"; do
  if [[ "${arg}" == "--config" || "${arg}" == --config=* ]]; then
    HAS_CONFIG_FLAG=true
  elif [[ "${arg}" == "--ear-chart" || "${arg}" == --ear-chart=* ]]; then
    HAS_EAR_CHART_FLAG=true
  elif [[ "${arg}" == "--slot-chart" || "${arg}" == --slot-chart=* ]]; then
    HAS_SLOT_CHART_FLAG=true
  fi
done

if [[ "${HAS_CONFIG_FLAG}" == "false" && -f "${REPO_ROOT}/results/sprint3/optimal_b2_config.json" ]]; then
  CONFIG_ARGS+=(--config "${REPO_ROOT}/results/sprint3/optimal_b2_config.json")
fi
if [[ "${HAS_EAR_CHART_FLAG}" == "false" && -f "${REPO_ROOT}/results/sprint6_9/ear_to_brain_chart.pt" ]]; then
  CONFIG_ARGS+=(--ear-chart "${REPO_ROOT}/results/sprint6_9/ear_to_brain_chart.pt")
fi
if [[ "${HAS_SLOT_CHART_FLAG}" == "false" ]]; then
  if [[ -f "${REPO_ROOT}/results/sprint10_13/slot_prefix_chart_35b.pt" ]]; then
    CONFIG_ARGS+=(--slot-chart "${REPO_ROOT}/results/sprint10_13/slot_prefix_chart_35b.pt")
  elif [[ -f "${REPO_ROOT}/results/sprint6_9/slot_prefix_chart.pt" ]]; then
    CONFIG_ARGS+=(--slot-chart "${REPO_ROOT}/results/sprint6_9/slot_prefix_chart.pt")
  fi
fi

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi
echo "Starting Project Arcuate B2-Live Voice Server at http://127.0.0.1:8020"
# The Hermes workstation shares one voice reservation with the on-demand workers.
if [[ "$(hostname)" == 6upFactory ]]; then
  exec /usr/bin/python3 -B "${REPO_ROOT}/../scripts/voice_gpu.py" exec "${PYTHON_BIN}" -m arcuate.live_server "${CONFIG_ARGS[@]}" "$@"
fi
exec "${PYTHON_BIN}" -m arcuate.live_server "${CONFIG_ARGS[@]}" "$@"
