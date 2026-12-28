#!/bin/bash
#
# Score stored walk-forward models with yield outliers put back.
# Official baselines directories are read only. Results go to
# ${CYBENCH_OUTPUT_ROOT}/include_yield_outliers/<country>/.
#
# Submit both memory tiers from the repo root:
#   bash cybench/runs/slurm/include_yield_outliers.sh submit
#   bash cybench/runs/slurm/include_yield_outliers.sh submit-cpu   # TabDPT and TST, inference on CPU
#
#SBATCH --job-name=cybench_outliers
#SBATCH --output=output/include_yield_outliers/logs/out_%A_%a.txt
#SBATCH --error=output/include_yield_outliers/logs/err_%A_%a.txt
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00

set -euo pipefail

if [[ -f "${SLURM_SUBMIT_DIR:-}/cybench/runs/slurm/slurm_common.sh" ]]; then
  export SLURM_DIR="${SLURM_SUBMIT_DIR}/cybench/runs/slurm"
else
  export SLURM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
# shellcheck source=slurm_common.sh
source "${SLURM_DIR}/slurm_common.sh"

LUSTRE_ROOT="${CYBENCH_OUTPUT_ROOT:-/lustre/backup/SHARED/AIN/agml/output}"
MANIFEST_DIR="${LUSTRE_ROOT}/include_yield_outliers/manifests"

submit_tier() {
  local manifest=$1
  local memory=$2
  local n
  n=$(awk 'NF && $1 !~ /^#/' "${manifest}" | wc -l)
  n=$((n))
  if [[ "${n}" -eq 0 ]]; then
    echo "No jobs in ${manifest}"
    return 0
  fi
  echo "Submitting ${n} tasks from ${manifest} with --mem=${memory}"
  sbatch \
    --mem="${memory}" \
    --array="0-$((n - 1))" \
    --export=ALL,JOB_MANIFEST="${manifest}" \
    "${SLURM_DIR}/include_yield_outliers.sh"
}

if [[ "${1:-}" == "submit" ]]; then
  module load 2024
  module load slurm
  module load Python/3.12.3-GCCcore-13.3.0
  cd "$(cd "${SLURM_DIR}/../../.." && pwd)"
  mkdir -p "${MANIFEST_DIR}" output/include_yield_outliers/logs
  poetry run python cybench/runs/analysis/include_yield_outliers.py \
    --baselines-root "${LUSTRE_ROOT}" \
    --horizon eos \
    --write-manifest "${MANIFEST_DIR}/countries.tsv"
  awk -F '\t' '$4 == "64G"' "${MANIFEST_DIR}/countries.tsv" > "${MANIFEST_DIR}/mem64.tsv"
  awk -F '\t' '$4 == "96G"' "${MANIFEST_DIR}/countries.tsv" > "${MANIFEST_DIR}/mem96.tsv"
  submit_tier "${MANIFEST_DIR}/mem64.tsv" 64G
  submit_tier "${MANIFEST_DIR}/mem96.tsv" 96G
  exit 0
fi

if [[ "${1:-}" == "submit-gpu" ]]; then
  module load 2024
  module load slurm
  module load Python/3.12.3-GCCcore-13.3.0
  cd "$(cd "${SLURM_DIR}/../../.." && pwd)"
  mkdir -p "${MANIFEST_DIR}" output/include_yield_outliers/logs
  if [[ ! -s "${MANIFEST_DIR}/countries.tsv" ]]; then
    poetry run python cybench/runs/analysis/include_yield_outliers.py \
      --baselines-root "${LUSTRE_ROOT}" \
      --horizon eos \
      --write-manifest "${MANIFEST_DIR}/countries.tsv"
  fi
  awk -F '\t' '$4 == "64G"' "${MANIFEST_DIR}/countries.tsv" > "${MANIFEST_DIR}/gpu_mem64.tsv"
  awk -F '\t' '$4 == "96G"' "${MANIFEST_DIR}/countries.tsv" > "${MANIFEST_DIR}/gpu_mem96.tsv"
  submit_gpu_tier() {
    local manifest=$1
    local memory=$2
    local n
    n=$(awk 'NF && $1 !~ /^#/' "${manifest}" | wc -l)
    n=$((n))
    if [[ "${n}" -eq 0 ]]; then
      echo "No jobs in ${manifest}"
      return 0
    fi
    echo "Submitting ${n} GPU tasks from ${manifest} with --mem=${memory} models=tabdpt,tst_lf"
    sbatch \
      --job-name=cybench_outliers_gpu \
      --partition="${SLURM_GPU_PARTITION:-gpu}" \
      --gpus=1 \
      --time="${SLURM_GPU_TIME_LIMIT:-2-00:00:00}" \
      --mem="${memory}" \
      --array="0-$((n - 1))" \
      --export=ALL,JOB_MANIFEST="${manifest}",OUTLIER_MODELS="tabdpt,tst_lf" \
      "${SLURM_DIR}/include_yield_outliers.sh"
  }
  submit_gpu_tier "${MANIFEST_DIR}/gpu_mem64.tsv" 64G
  submit_gpu_tier "${MANIFEST_DIR}/gpu_mem96.tsv" 96G
  exit 0
fi

if [[ "${1:-}" == "submit-cpu" ]]; then
  module load 2024
  module load slurm
  module load Python/3.12.3-GCCcore-13.3.0
  cd "$(cd "${SLURM_DIR}/../../.." && pwd)"
  mkdir -p "${MANIFEST_DIR}" output/include_yield_outliers/logs
  if [[ ! -s "${MANIFEST_DIR}/countries.tsv" ]]; then
    poetry run python cybench/runs/analysis/include_yield_outliers.py \
      --baselines-root "${LUSTRE_ROOT}" \
      --horizon eos \
      --write-manifest "${MANIFEST_DIR}/countries.tsv"
  fi
  awk -F '\t' '$4 == "64G"' "${MANIFEST_DIR}/countries.tsv" > "${MANIFEST_DIR}/cpu_gpu_models_mem64.tsv"
  awk -F '\t' '$4 == "96G"' "${MANIFEST_DIR}/countries.tsv" > "${MANIFEST_DIR}/cpu_gpu_models_mem96.tsv"
  submit_cpu_tier() {
    local manifest=$1
    local memory=$2
    local walltime=$3
    local n
    n=$(awk 'NF && $1 !~ /^#/' "${manifest}" | wc -l)
    n=$((n))
    if [[ "${n}" -eq 0 ]]; then
      echo "No jobs in ${manifest}"
      return 0
    fi
    echo "Submitting ${n} CPU tasks from ${manifest} with --mem=${memory} --time=${walltime} models=tabdpt,tst_lf"
    sbatch \
      --job-name=cybench_outliers_cpu \
      --time="${walltime}" \
      --mem="${memory}" \
      --array="0-$((n - 1))" \
      --export=ALL,JOB_MANIFEST="${manifest}",OUTLIER_MODELS="tabdpt+tst_lf",CYBENCH_FORCE_CPU="1" \
      "${SLURM_DIR}/include_yield_outliers.sh"
  }
  submit_cpu_tier "${MANIFEST_DIR}/cpu_gpu_models_mem64.tsv" 64G 12:00:00
  submit_cpu_tier "${MANIFEST_DIR}/cpu_gpu_models_mem96.tsv" 96G 24:00:00
  exit 0
fi

slurm_setup
if [[ "${CYBENCH_FORCE_CPU:-}" == "1" ]]; then
  export CUDA_VISIBLE_DEVICES=""
fi
mkdir -p output/include_yield_outliers/logs

JOB_MANIFEST="${JOB_MANIFEST:-${MANIFEST_DIR}/countries.tsv}"
line=$(awk 'NF && $1 !~ /^#/' "${JOB_MANIFEST}" | awk "NR == ${SLURM_ARRAY_TASK_ID:-0} + 1")
if [[ -z "${line}" ]]; then
  echo "No manifest line for array task ${SLURM_ARRAY_TASK_ID:-0} in ${JOB_MANIFEST}" >&2
  exit 1
fi

IFS=$'\t' read -r COUNTRY VERSION BASELINES_DIR MEMORY <<< "${line}"
OUTPUT_DIR="${LUSTRE_ROOT}/include_yield_outliers/${COUNTRY}"
echo "Include yield outliers | ${COUNTRY} | v${VERSION} | mem=${MEMORY}"
echo "  baselines=${BASELINES_DIR} (read-only)"
echo "  output=${OUTPUT_DIR}"

# sbatch --export splits on commas, so model lists use "+".
OUTLIER_MODELS="${OUTLIER_MODELS//+/,}"
OUTLIER_CROPS="${OUTLIER_CROPS:-maize,wheat}"
PREPARE_ARGS=()
if [[ "${OUTLIER_PREPARE_ONLY:-}" == "1" ]]; then
  PREPARE_ARGS+=(--prepare-only)
fi
poetry run python cybench/runs/analysis/include_yield_outliers.py \
  --baselines-dir "${BASELINES_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --country "${COUNTRY}" \
  --crops "${OUTLIER_CROPS}" \
  --models "${OUTLIER_MODELS:-cpu-pandas}" \
  --horizon eos \
  --seeds auto \
  --skip-existing \
  "${PREPARE_ARGS[@]}"
