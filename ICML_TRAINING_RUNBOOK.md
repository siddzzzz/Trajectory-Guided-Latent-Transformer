# ICML Cloud GPU Training & Evaluation Runbook

This runbook reproduces every empirical table and figure required for the ICML revision of **Trajectory-Guided Latent Transformers (TGL)** on an NVIDIA L4 (24GB) or A100/H100 cloud GPU.

## 1. Environment Setup (Cloud GPU)
```bash
pip install -r TGL_Code_Supplement/requirements.txt
pip install scipy scikit-learn sentence-transformers peft matplotlib
```

Verify the full pipeline locally or on cloud before starting long runs:
```bash
python -m unittest tests/test_icml_pipeline.py -v
```

## 2. Training Phases (Controlled Suite)

Preview all commands first:
```bash
python scripts/run_icml_cloud_suite.py --phase all --dry_run
```

### Phase A: Held-Out WikiText-103 4-Way Symbiosis Ablation (82M, L=512, 3 seeds)
Tests `none` (No-Forecast), `no_sg` (Unconditioned w/o Stop-Grad), `ema` (EMA Teacher), `cond_sg` (Legacy Cond+SG), and `uncond_sg` (Unconditioned Detached Symbiosis, Ours) on official held-out WikiText-103 `test`:
```bash
python scripts/run_icml_cloud_suite.py --phase ablation_symbiosis --seeds 42 43 44
```

### Phase B: Temporal Granularity K & Chunk-Horizon C Invariance (L in {512, 1024})
Tests `K in {4, 8, 16}` at `L=512` and `K in {8, 16, 32}` at `L=1024`:
```bash
python scripts/run_icml_cloud_suite.py --phase ablation_granularity --seeds 42 43 44
```

### Phase C: OpenWebText Pretraining at L=1024 (~350M Scale, 4 Controlled Models)
Trains:
1. `24L_standard` (~355M params, 100% KV-cache)
2. `12L_standard` (~203M params, 50% KV-cache — depth-matched)
3. `12L_wide_ffn` (~321M–345M params, 50% KV-cache — **both param- AND KV-matched**)
4. `12L_tgl` (~320M active params, 50% generator KV-cache)
```bash
python scripts/run_icml_cloud_suite.py --phase main_1024 --seeds 42 43 44
```

### Phase D: Pretrained 1.5B LLM + 50%-KV Pruned TGL Adapter Track
```bash
python scripts/run_icml_cloud_suite.py --phase llm_adapter --base_llm Qwen/Qwen2.5-1.5B
```

## 3. ICML Comprehensive Evaluation, Probing & Figures
After checkpoints finish training:
```bash
python eval_icml_suite.py \
  --ckpt_24l checkpoints/icml/main_1024/24L_standard_seed42/openwebtext-10/best_model_baseline_modern.pt \
  --ckpt_12l checkpoints/icml/main_1024/12L_standard_seed42/openwebtext-10/best_model_baseline_modern.pt \
  --ckpt_12l_wide checkpoints/icml/main_1024/12L_wide_ffn_seed42/openwebtext-10/best_model_baseline_modern.pt \
  --ckpt_tgl checkpoints/icml/main_1024/12L_tgl_seed42/openwebtext-10/best_model_tgl_modern.pt \
  --num_prompts 100 \
  --num_pairs 100 \
  --gen_lengths 256 512 1024 2048

python scripts/generate_icml_figures.py --results icml_eval_results.json --out_dir paper/Figures
python scripts/populate_paper_tables.py --metrics_glob "checkpoints/icml/**/*.json" --eval_json icml_eval_results.json
```
