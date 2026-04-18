#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TWOSTAGE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$TWOSTAGE_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET_SOURCE_DIR="${DATASET_SOURCE_DIR:-/tmp/dataset/leida}"
DATASET_VERSION_ROOT="${DATASET_VERSION_ROOT:-/tmp/dataset/leida_v1}"
LINK_MODE="${LINK_MODE:-auto}"
SEED="${SEED:-3407}"
TRAIN_POOL_COUNT="${TRAIN_POOL_COUNT:-8}"
TRAIN_POOL_SEED_STRIDE="${TRAIN_POOL_SEED_STRIDE:-1000}"

echo "[prepare_openi_leida_artifacts] twostage_root=${TWOSTAGE_ROOT}"
echo "[prepare_openi_leida_artifacts] dataset_source_dir=${DATASET_SOURCE_DIR}"
echo "[prepare_openi_leida_artifacts] dataset_version_root=${DATASET_VERSION_ROOT}"
echo "[prepare_openi_leida_artifacts] train_pool_count=${TRAIN_POOL_COUNT}"

"${PYTHON_BIN}" scripts/prepare_openi_leida_dataset.py \
  --source-dir "${DATASET_SOURCE_DIR}" \
  --output-root "${DATASET_VERSION_ROOT}" \
  --link-mode "${LINK_MODE}"

"${PYTHON_BIN}" build_priors.py \
  --seed "${SEED}" \
  --force \
  --train_data_dir "${DATASET_VERSION_ROOT}/train" \
  --test_data_dir "${DATASET_VERSION_ROOT}/test" \
  --strict_quality_gate 1 \
  --use_valid_for_prior_fit 1 \
  --use_valid_for_robust_stats 1 \
  --prior_autotune 1 \
  --prior_calibrate 1 \
  --prior_tune_use_target 1 \
  --prior_tune_use_testing_loader 0 \
  --use_target_for_weakzone_ref 1 \
  --train_rounds 1 \
  --valid_rounds 1 \
  --train_pool_count "${TRAIN_POOL_COUNT}" \
  --train_pool_seed_stride "${TRAIN_POOL_SEED_STRIDE}" \
  --data_build_backend threading \
  --stage1_feat_backend serial \
  --data_n_jobs -1 \
  --umap_seeded 1 \
  --umap_n_jobs 1 \
  --hdbscan_core_dist_n_jobs -1

echo "[prepare_openi_leida_artifacts] done"
