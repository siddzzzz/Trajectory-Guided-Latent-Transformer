import json
import os
import shutil
import zipfile


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUNDLE_DIR = os.path.join(ROOT, "colab_upload")
ZIP_PATH = os.path.join(ROOT, "colab_upload.zip")

FILES_TO_COPY = [
    "models/__init__.py",
    "models/modern_backbone.py",
    "models/tgl_modern.py",
    "models/llm_tgl_adapter.py",
    "models/baseline_transformer.py",
    "models/tgl_transformer.py",
    "models/tgl_transformer_v2.py",
    "dataset.py",
    "train.py",
    "train_llm_adapter.py",
    "eval_icml_suite.py",
    "test_intervention.py",
    "scripts/run_icml_cloud_suite.py",
    "scripts/generate_icml_figures.py",
    "scripts/populate_paper_tables.py",
    "tests/test_icml_pipeline.py",
]

REQUIREMENTS_COLAB = """torch>=2.3.0
transformers>=4.45.0
datasets>=2.18.0
scipy>=1.11.0
scikit-learn>=1.3.0
sentence-transformers>=2.6.0
peft>=0.10.0
matplotlib>=3.8.0
numpy>=1.24.0
tqdm>=4.66.0
accelerate>=0.30.0
"""

README_COLAB = """# TGL ICML — Google Colab Pro Upload & Execution Guide

## 1. What to Upload to Google Drive
Upload ONLY this `colab_upload/` folder (or upload `colab_upload.zip` and extract it) into your Google Drive at:
`MyDrive/TGL_ICML/`

Exact structure inside `MyDrive/TGL_ICML/`:
- `models/` (`__init__.py`, `modern_backbone.py`, `tgl_modern.py`, `llm_tgl_adapter.py`, `baseline_transformer.py`, `tgl_transformer.py`, `tgl_transformer_v2.py`)
- `scripts/` (`run_icml_cloud_suite.py`, `generate_icml_figures.py`, `populate_paper_tables.py`)
- `tests/` (`test_icml_pipeline.py`)
- `dataset.py`, `train.py`, `train_llm_adapter.py`, `eval_icml_suite.py`, `test_intervention.py`
- `requirements_colab.txt`, `README_COLAB.md`, `TGL_ICML_Colab_Pro.ipynb`

Total upload size is under **300 KB** (datasets are automatically streamed and cached inside Drive on Colab).

## 2. How to Run in Google Colab Pro
1. Open Google Colab (`https://colab.research.google.com/`), go to **File -> Open notebook -> Google Drive**, and open `TGL_ICML/TGL_ICML_Colab_Pro.ipynb`.
2. Switch Runtime to **GPU (A100 40GB or L4 24GB)**.
3. Configure `SCALE_TIER` and `OWT_MAX_TOKENS` in **Cell 4** (`colab_190m` + `300M tokens` for monthly Pro credits, or `hero_350m` + `300M-1.1B tokens` on L4/A100).
4. Run cells top-to-bottom.

## 3. Crash-Proof Auto-Saving & Resume (Zero Lost Progress)
- Every `train.py` run saves intermediate checkpoints atomically every **500 steps** OR every **15 minutes** (whichever occurs first) AND on epoch completion / interrupt, immediately mirroring `latest_checkpoint_*.pt`, `best_model_*.pt`, and `metrics_*.json` to `MyDrive/TGL_ICML_PERSIST/checkpoints/...`.
- `train_llm_adapter.py` saves mid-epoch checkpoints every **250 steps** OR **15 minutes** to `latest_llm_tgl_adapter.pt` + Drive.
- If Colab disconnects or times out: simply reconnect, mount Drive, and re-run the notebook. Finished runs are skipped automatically, and any interrupted run restores from Drive and resumes at the exact step and epoch!
"""


def build_notebook() -> dict:
    def md_cell(text: str):
        return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}

    def code_cell(code: str):
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code.splitlines()],
        }

    cells = [
        md_cell(
            """# TGL (Trajectory-Guided Latent Transformer) — ICML Colab Pro Training & Eval

This notebook runs the complete modernized ICML experimental suite with **automatic Google Drive persistence**:
- **Step + Time Checkpointing:** Every `500` steps OR `15` minutes (whichever comes first), checkpoints & metrics are atomically mirrored to Google Drive.
- **Seamless Auto-Resume:** If your Colab session disconnects, simply re-run the cells. Already-finished runs are skipped, and interrupted runs restore `latest_checkpoint_*.pt` from Drive and resume at the exact step."""
        ),
        code_cell(
            """# Cell 1: Mount Google Drive, Detect GPU, Sync Code & Persistent Cache
from google.colab import drive
drive.mount('/content/drive')

import os, shutil, torch, zipfile

# Auto-locate uploaded bundle on Drive (either folder MyDrive/TGL_ICML or colab_upload.zip)
CANDIDATE_DIRS = [
    '/content/drive/MyDrive/TGL_ICML',
    '/content/drive/MyDrive/colab_upload',
]
SRC_DIR = next((d for d in CANDIDATE_DIRS if os.path.exists(os.path.join(d, 'train.py'))), None)
if SRC_DIR is None and os.path.exists('/content/drive/MyDrive/colab_upload.zip'):
    os.makedirs('/content/drive/MyDrive/TGL_ICML', exist_ok=True)
    with zipfile.ZipFile('/content/drive/MyDrive/colab_upload.zip', 'r') as zf:
        zf.extractall('/content/drive/MyDrive/TGL_ICML')
    SRC_DIR = '/content/drive/MyDrive/TGL_ICML'

assert SRC_DIR is not None, "Upload colab_upload/ to MyDrive/TGL_ICML (or upload MyDrive/colab_upload.zip)!"

WORK_DIR = '/content/tgl_work'
PERSIST_DIR = '/content/drive/MyDrive/TGL_ICML_PERSIST'
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(os.path.join(PERSIST_DIR, 'data'), exist_ok=True)
os.makedirs(os.path.join(PERSIST_DIR, 'checkpoints'), exist_ok=True)
os.makedirs(os.path.join(PERSIST_DIR, 'results'), exist_ok=True)

# Copy lightweight code files to fast local SSD
shutil.copytree(SRC_DIR, WORK_DIR, dirs_exist_ok=True)

# Symlink data/ to Drive so tokenized OpenWebText & WikiText-103 .bin caches persist across restarts
local_data = os.path.join(WORK_DIR, 'data')
if os.path.islink(local_data):
    os.unlink(local_data)
elif os.path.exists(local_data):
    shutil.rmtree(local_data)
os.symlink(os.path.join(PERSIST_DIR, 'data'), local_data)

%cd /content/tgl_work
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB")
else:
    print("WARNING: No CUDA GPU attached! Change Runtime -> Hardware accelerator -> A100 or L4.")"""
        ),
        code_cell(
            """# Cell 2: Install Dependencies & Run Pipeline Verification Self-Test
!pip install -q -r requirements_colab.txt
!python -m unittest tests/test_icml_pipeline.py -v"""
        ),
        code_cell(
            """# Cell 3: Global Training Budget & Persistence Knobs
import json, os, subprocess, sys

# Choose 'colab_190m' (fits monthly Colab Pro credits cleanly) or 'hero_350m' (24GB L4 / 40GB A100 multi-session)
SCALE_TIER = 'colab_190m'  # @param ['colab_190m', 'hero_350m']
OWT_MAX_TOKENS = 300_000_000   # 300M tokens (~3 OpenWebText shards). Set None for full ~1.1B tokens.
WT_MAX_TOKENS = None           # None = full official WikiText-103 (~117M tokens)
SEEDS = [42]                   # Add 43, 44 for 3-seed variance if budget allows
BASE_LLM = 'Qwen/Qwen2.5-1.5B' # Phase D pretrained LLM track

# Crash-proof checkpoint frequency
SAVE_EVERY_STEPS = 500
SAVE_EVERY_MINUTES = 15.0

PERSIST_DIR = '/content/drive/MyDrive/TGL_ICML_PERSIST'
PREFIX = 'colab_' if SCALE_TIER == 'colab_190m' else ''
BATCH_SIZE = 16 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 30e9) else 8
ACCUM_STEPS = 256 // (BATCH_SIZE * 1)  # Keeps effective batch = 256 (adjust down if desired)

def is_run_finished(metrics_path: str) -> bool:
    if not os.path.exists(metrics_path):
        return False
    try:
        with open(metrics_path, 'r') as f:
            data = json.load(f)
        return any(e.get('epoch') == 'test' for e in data)
    except Exception:
        return False

def run_train_job(run_name: str, extra_args: list):
    local_ckpt = os.path.join('/content/tgl_work/checkpoints', run_name)
    drive_ckpt = os.path.join(PERSIST_DIR, 'checkpoints', run_name)
    metrics_local = os.path.join(local_ckpt, 'metrics.json')
    metrics_drive = os.path.join(drive_ckpt, 'metrics.json')
    os.makedirs(local_ckpt, exist_ok=True)
    os.makedirs(drive_ckpt, exist_ok=True)

    if is_run_finished(metrics_drive):
        print(f"[SKIP] {run_name} already completed and synced to Drive ({metrics_drive}).")
        return

    cmd = [
        sys.executable, 'train.py',
        '--checkpoint_dir', local_ckpt,
        '--metrics_file', metrics_local,
        '--drive_sync_dir', drive_ckpt,
        '--save_every_steps', str(SAVE_EVERY_STEPS),
        '--save_every_minutes', str(SAVE_EVERY_MINUTES),
        '--precision', 'bf16',
        '--eval_test',
    ] + extra_args
    print(f"\\n[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)"""
        ),
        code_cell(
            """# Cell 4: Phase A — Held-Out WikiText-103 5-Way Symbiosis Ablation (L=512, 82M)
SYMBIOSIS_MODES = ['none', 'no_sg', 'ema', 'cond_sg', 'uncond_sg']
for mode in SYMBIOSIS_MODES:
    for seed in SEEDS:
        extra = [
            '--model_type', 'tgl_modern',
            '--preset', '82M_ablation_tgl',
            '--symbiosis_mode', mode,
            '--dataset', 'wikitext103',
            '--max_seq_len', '512',
            '--prompt_len', '64',
            '--K', '8',
            '--epochs', '3',
            '--batch_size', '16',
            '--accumulate_steps', '4',
            '--lr', '3e-4',
            '--compile',
            '--seed', str(seed),
        ]
        if WT_MAX_TOKENS is not None:
            extra += ['--max_tokens', str(WT_MAX_TOKENS)]
        run_train_job(f'ablation_symbiosis/{mode}_seed{seed}', extra)"""
        ),
        code_cell(
            """# Cell 5: Phase B — Granularity K & Chunk-Horizon C Invariance (WikiText-103, L in {512, 1024})
GRANULARITY_CONFIGS = [
    (512, 4),
    (512, 8),
    (512, 16),
    (1024, 8),
    (1024, 16),
    (1024, 32),
]
for seq_len, k_val in GRANULARITY_CONFIGS:
    for seed in SEEDS:
        bs = 16 if seq_len == 512 else 8
        acc = 4 if seq_len == 512 else 8
        extra = [
            '--model_type', 'tgl_modern',
            '--preset', '82M_ablation_tgl',
            '--symbiosis_mode', 'uncond_sg',
            '--dataset', 'wikitext103',
            '--max_seq_len', str(seq_len),
            '--prompt_len', '64',
            '--K', str(k_val),
            '--epochs', '3',
            '--batch_size', str(bs),
            '--accumulate_steps', str(acc),
            '--lr', '3e-4',
            '--compile',
            '--seed', str(seed),
        ]
        if WT_MAX_TOKENS is not None:
            extra += ['--max_tokens', str(WT_MAX_TOKENS)]
        run_train_job(f'ablation_granularity/L{seq_len}_K{k_val}_seed{seed}', extra)"""
        ),
        code_cell(
            """# Cell 6: Phase C — OpenWebText L=1024 Controlled 4-Model Suite
MAIN_PRESETS = [f'{PREFIX}24L_standard', f'{PREFIX}12L_standard', f'{PREFIX}12L_wide_ffn', f'{PREFIX}12L_tgl']
for preset in MAIN_PRESETS:
    mtype = 'tgl_modern' if 'tgl' in preset else 'baseline_modern'
    for seed in SEEDS:
        extra = [
            '--model_type', mtype,
            '--preset', preset,
            '--symbiosis_mode', 'uncond_sg',
            '--dataset', 'openwebtext-10',
            '--max_seq_len', '1024',
            '--prompt_len', '128',
            '--min_prompt_len', '32',
            '--max_prompt_len', '256',
            '--epochs', '1',
            '--batch_size', str(BATCH_SIZE),
            '--accumulate_steps', str(max(1, 128 // BATCH_SIZE)),
            '--lr', '3e-4',
            '--compile',
            '--seed', str(seed),
        ]
        if OWT_MAX_TOKENS is not None:
            extra += ['--max_tokens', str(OWT_MAX_TOKENS)]
        run_train_job(f'main_1024/{preset}_seed{seed}', extra)"""
        ),
        code_cell(
            """# Cell 7: Phase D — Pretrained 1.5B Modern LLM + 50%-KV Pruned TGL Adapter Track
llm_drive = f'{PERSIST_DIR}/checkpoints/llm_pruned50_tgl'
if os.path.exists(os.path.join(llm_drive, 'llm_adapter_metrics.json')):
    print('[SKIP] Pretrained LLM adapter already completed on Drive.')
else:
    subprocess.run([
        sys.executable, 'train_llm_adapter.py',
        '--base_model', BASE_LLM,
        '--dataset', 'wikitext103',
        '--max_seq_len', '1024',
        '--prompt_len', '128',
        '--K', '16',
        '--keep_layers', '14',
        '--use_lora',
        '--batch_size', '2',
        '--accumulate_steps', '8',
        '--epochs', '2',
        '--max_tokens', '30000000',
        '--save_every_steps', '250',
        '--save_every_minutes', str(SAVE_EVERY_MINUTES),
        '--output_dir', '/content/tgl_work/checkpoints/llm_pruned50_tgl',
        '--drive_sync_dir', llm_drive,
    ], check=True)"""
        ),
        code_cell(
            """# Cell 8: Phase E — Comprehensive Evaluation, Publication Figures & LaTeX Export
seed_eval = SEEDS[0]
def best_ckpt(preset_name: str, mtype: str) -> str:
    d_name = f'{PERSIST_DIR}/checkpoints/main_1024/{preset_name}_seed{seed_eval}'
    p_drive = os.path.join(d_name, f'best_model_{mtype}.pt')
    p_local = f'/content/tgl_work/checkpoints/main_1024/{preset_name}_seed{seed_eval}/openwebtext-10/best_model_{mtype}.pt'
    return p_local if os.path.exists(p_local) else p_drive

subprocess.run([
    sys.executable, 'eval_icml_suite.py',
    '--tier', SCALE_TIER,
    '--ckpt_24l', best_ckpt(f'{PREFIX}24L_standard', 'baseline_modern'),
    '--ckpt_12l', best_ckpt(f'{PREFIX}12L_standard', 'baseline_modern'),
    '--ckpt_12l_wide', best_ckpt(f'{PREFIX}12L_wide_ffn', 'baseline_modern'),
    '--ckpt_tgl', best_ckpt(f'{PREFIX}12L_tgl', 'tgl_modern'),
    '--num_prompts', '100',
    '--num_pairs', '100',
    '--gen_lengths', '256', '512', '1024', '2048',
    '--batch_sizes', '1', '8',
    '--out_json', 'icml_eval_results.json',
    '--out_details', 'icml_eval_detailed.json',
], check=True)

subprocess.run([sys.executable, 'scripts/generate_icml_figures.py', '--results', 'icml_eval_results.json', '--out_dir', 'paper_figures_out'], check=True)
subprocess.run([
    sys.executable, 'scripts/populate_paper_tables.py',
    '--metrics_glob', f'{PERSIST_DIR}/checkpoints/**/*.json',
    '--eval_json', 'icml_eval_results.json',
    '--out_tex', 'generated_tables_snippet.tex',
], check=True)

results_drive = f'{PERSIST_DIR}/results'
os.makedirs(results_drive, exist_ok=True)
for fn in ('icml_eval_results.json', 'icml_eval_detailed.json', 'generated_tables_snippet.tex'):
    shutil.copy2(fn, os.path.join(results_drive, fn))
shutil.copytree('paper_figures_out', os.path.join(results_drive, 'paper_figures_out'), dirs_exist_ok=True)
print('All evaluation JSONs, figures, and LaTeX tables saved to:', results_drive)"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main():
    nb = build_notebook()
    nb_root_path = os.path.join(ROOT, "TGL_ICML_Colab_Pro.ipynb")
    with open(nb_root_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    if os.path.exists(BUNDLE_DIR):
        shutil.rmtree(BUNDLE_DIR)
    os.makedirs(BUNDLE_DIR, exist_ok=True)

    for rel in FILES_TO_COPY:
        src = os.path.join(ROOT, rel)
        dst = os.path.join(BUNDLE_DIR, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)

    shutil.copy2(nb_root_path, os.path.join(BUNDLE_DIR, "TGL_ICML_Colab_Pro.ipynb"))
    with open(os.path.join(BUNDLE_DIR, "requirements_colab.txt"), "w", encoding="utf-8") as f:
        f.write(REQUIREMENTS_COLAB)
    with open(os.path.join(BUNDLE_DIR, "README_COLAB.md"), "w", encoding="utf-8") as f:
        f.write(README_COLAB)

    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for dirpath, _, filenames in os.walk(BUNDLE_DIR):
            for fn in sorted(filenames):
                full_p = os.path.join(dirpath, fn)
                arc_p = os.path.relpath(full_p, BUNDLE_DIR)
                zf.write(full_p, arc_p)

    print(f"Created clean Colab upload bundle at: {BUNDLE_DIR}")
    print(f"Created zipped Colab bundle at: {ZIP_PATH} ({os.path.getsize(ZIP_PATH) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
