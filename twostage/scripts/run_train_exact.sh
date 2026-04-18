#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TWOSTAGE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$TWOSTAGE_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"

CUDA_VISIBLE_DEVICES=0 "${PYTHON_BIN}" train.py \
  --cuda 0 \
  --batch_size 32 \
  --lr -1 \
  --lr_scheduler_mode fixed \
  --lr_step_size 50 \
  --lr_gamma 0.5 \
  --num_workers 8 \
  --num_layers 24 \
  --ratio 2 \
  --ls 51 \
  --ss 5 \
  --dp 0.5 \
  --hard 80 \
  --max_epoch 100 \
  --train_pool_count 8 \
  --pool_cycle_epochs 2 \
  --pool_warmup_epochs 0 \
  --seed 3407 \
  --amp auto \
  --use_attention 0 \
  --gate_bias_init -1.2 \
  --gate_attn_bias_init -0.2 \
  --quality_floor 0.15 \
  --quality_conf_weight 0.6 \
  --quality_margin_weight 0.4 \
  --prior_suppress_floor 0.05 \
  --attn_suppress_floor 0.30 \
  --g_attn_floor 0.01 \
  --g_prior_cap 0.22 \
  --g_attn_cap 0.25 \
  --enable_rcvg 1 \
  --rcvg_cutoff 0.70 \
  --rcvg_temp 0.12 \
  --rcvg_max_suppress 0.08 \
  --rcvg_min_keep 0.92 \
  --anchor_loss_weight 0.7 \
  --attn_loss_weight 0.05 \
  --label_smoothing 0.02 \
  --best_mode_policy no_harm \
  --grad_clip 0.5 \
  --nonfinite_policy skip \
  --early_stop_patience 20 \
  --early_stop_min_delta 0.0001 \
  --early_stop_min_epoch 25 \
  --checkpoint_select mini_loss \
  --joint_valid_weight 0.55 \
  --joint_mini_weight 0.45 \
  --targetmini_soft_guard 0 \
  --targetmini_loss_guard 0.02 \
  --targetmini_acc_guard 0.005 \
  --fused_prefer_enable 1 \
  --fused_prefer_loss_tol 0.0015 \
  --fused_prefer_acc_tol 0.0003 \
  --pair_sampler_enable 0
