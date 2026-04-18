# JupyterLab Run Guide

This repository can run on JupyterLab, but the GitHub version does not include the large local dataset or generated `twostage/artifacts/` cache files.

For the OpenI-style mounted dataset layout:

- dataset root: `/tmp/dataset`
- radar dataset dir: `/tmp/dataset/leida`

the JupyterLab workflow is:

1. install the Python environment
2. create a `train/` + `test/` wrapper around `/tmp/dataset/leida`
3. rebuild Stage1 priors and window caches with `train_pool_count=8`
4. run the exact Stage2 training command

## 1. Install Environment

From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements-jupyterlab.txt
python -m ipykernel install --user --name two-stage --display-name "Python (two-stage)"
```

## 2. Prepare Dataset Wrapper And Artifacts

From `twostage/`:

```bash
cd twostage
bash scripts/prepare_openi_leida_artifacts.sh
```

That script assumes:

- source data dir: `/tmp/dataset/leida`
- generated wrapper dir: `/tmp/dataset/leida_v1`

It creates:

- `/tmp/dataset/leida_v1/train`
- `/tmp/dataset/leida_v1/test`
- `twostage/artifacts/windows/*`
- `twostage/artifacts/priors/*`
- `twostage/artifacts/windows/train_pools/pool_00` ... `pool_07`

`train_pool_count=8` is intentional so that the exact training command below can run without missing pool files.

## 3. Run The Exact Training Parameters

From `twostage/`:

```bash
bash scripts/run_train_exact.sh
```

The script uses this exact training parameter set:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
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
```

## 4. Run Inside A Notebook Cell

You can also run the same flow from a Jupyter notebook:

```python
%cd /path/to/two-stage/twostage
!bash scripts/prepare_openi_leida_artifacts.sh
!bash scripts/run_train_exact.sh
```

## Notes

- `train.py` does not read raw dataset paths directly. It reads `twostage/artifacts/windows/*` and `twostage/artifacts/priors/*`.
- Because of that, the artifact-preparation step is required before the exact training command.
- If the mounted dataset changes or you delete `twostage/artifacts/`, rerun `bash scripts/prepare_openi_leida_artifacts.sh`.
