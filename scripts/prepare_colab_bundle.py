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
    "tests/__init__.py",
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

# Auto-locate uploaded bundle on Drive or local Colab sidebar (/content/colab_upload.zip)
CANDIDATE_DIRS = [
    '/content/drive/MyDrive/TGL_ICML',
    '/content/drive/MyDrive/colab_upload',
]
SRC_DIR = next((d for d in CANDIDATE_DIRS if os.path.exists(os.path.join(d, 'train.py'))), None)
if SRC_DIR is None:
    zip_candidates = ['/content/drive/MyDrive/colab_upload.zip', '/content/colab_upload.zip']
    zip_src = next((z for z in zip_candidates if os.path.exists(z)), None)
    if zip_src is not None:
        os.makedirs('/content/drive/MyDrive/TGL_ICML', exist_ok=True)
        with zipfile.ZipFile(zip_src, 'r') as zf:
            zf.extractall('/content/drive/MyDrive/TGL_ICML')
        SRC_DIR = '/content/drive/MyDrive/TGL_ICML'

assert SRC_DIR is not None, "Upload colab_upload/ to MyDrive/TGL_ICML, or upload colab_upload.zip to MyDrive/ or Colab!"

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
!python tests/test_icml_pipeline.py -v"""
        ),
        code_cell(
            """# Cell 3: Global Training Budget & Persistence Knobs
import json, os, subprocess, sys

# Choose 'colab_190m' (fits monthly Colab Pro credits cleanly) or 'hero_350m' (24GB L4 / 40GB A100 multi-session)
SCALE_TIER = 'hero_350m'  # @param ['colab_190m', 'hero_350m']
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
        sys.executable, '-u', 'train.py',
        '--checkpoint_dir', local_ckpt,
        '--metrics_file', metrics_local,
        '--drive_sync_dir', drive_ckpt,
        '--save_every_steps', str(SAVE_EVERY_STEPS),
        '--save_every_minutes', str(SAVE_EVERY_MINUTES),
        '--precision', 'bf16',
        '--eval_test',
    ] + extra_args
    print(f"\\n[RUN] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end='', flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)"""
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
            """# Cell 5.5: 15-Minute Gatekeeper Verification (82M 8L Baseline vs Upgraded TGL on 40M Tokens)
# Run BEFORE Cell 6 on A100 (~15 min on L4 / ~6 min on A100) to confirm temporal separation, zero collapse, and active steering.
run_train_job('gatekeeper/base8L', [
    '--model_type', 'baseline_modern',
    '--d_model', '512', '--num_heads', '8', '--d_ff', '1408', '--num_layers', '8',
    '--dataset', 'wikitext103', '--max_tokens', '40000000',
    '--max_seq_len', '512', '--prompt_len', '64',
    '--epochs', '1', '--batch_size', '16', '--accumulate_steps', '4',
    '--lr', '3e-4', '--compile', '--seed', '42',
])
run_train_job('gatekeeper_v2/tgl8L', [
    '--model_type', 'tgl_modern',
    '--preset', '82M_ablation_tgl',
    '--symbiosis_mode', 'uncond_sg',
    '--dataset', 'wikitext103', '--max_tokens', '40000000',
    '--max_seq_len', '512', '--prompt_len', '64', '--K', '8',
    '--lambda_fore', '0.5', '--prompt_attn_drop_p', '0.15', '--train_windows', '1',
    '--epochs', '1', '--batch_size', '16', '--accumulate_steps', '4',
    '--lr', '3e-4', '--compile', '--seed', '42',
])

import json as _json, math as _math, torch as _torch, torch.nn.functional as _F
from torch.utils.data import DataLoader as _DL
from dataset import get_dataset_and_tokenizer as _gdt
from models.modern_backbone import MODERN_PRESETS as _MP
from models.tgl_modern import TGLModern as _TGLM
from eval_icml_suite import _svd_effective_rank as _rank

for _rname in ('gatekeeper/base8L', 'gatekeeper_v2/tgl8L'):
    _mdata = _json.load(open(f"{PERSIST_DIR}/checkpoints/{_rname}/metrics.json"))
    _t = next((e for e in _mdata if e.get('epoch') == 'test'), {})
    print(f"{_rname:20s} | Test Cont PPL: {_t.get('test_perplexity', float('nan')):.3f} | Full PPL: {_t.get('test_full_perplexity')}")

_dev = _torch.device('cuda' if _torch.cuda.is_available() else 'cpu')
_, _, _test_ds, _tok = _gdt('wikitext103', max_seq_len=512, return_test=True)
_batches = [b for _, b in zip(range(32), _DL(_test_ds, batch_size=8, shuffle=False))]
_cfg = _MP['82M_ablation_tgl']
_tgl = _TGLM(
    vocab_size=_tok.vocab_size, d_model=_cfg['d_model'], num_heads=_cfg['num_heads'],
    d_ff=_cfg['d_ff'], num_layers=_cfg['num_layers'], max_seq_len=512, K=8,
    planner_layers=_cfg['planner_layers'], num_kv_heads=_cfg['num_kv_heads'], symbiosis_mode='uncond_sg',
).to(_dev)
_ckpt = f"{PERSIST_DIR}/checkpoints/gatekeeper_v2/tgl8L/best_model_tgl_modern.pt"
_tgl.load_state_dict(_torch.load(_ckpt, map_location=_dev)['model_state_dict'])
_tgl.eval()

_losses = {m: 0.0 for m in ('normal', 'zero', 'random', 'shuffle', 'cross_swap')}
_G_all, _H_all, _cos_all, _g_mean_norms, _g_acc, _t_acc = [], [], [], [], 0.0, 0.0
with _torch.no_grad(), _torch.amp.autocast('cuda', dtype=_torch.bfloat16):
    for _bi, (_x, _y) in enumerate(_batches):
        _x, _y = _x.to(_dev), _y.to(_dev)
        _B, _N = _x.shape
        for _ab in (None, 'zero', 'random', 'shuffle'):
            _, _G, _, _lt, _, _ = _tgl(_x, prompt_len=64, targets=_y, ablation_mode=_ab)
            _losses[_ab or 'normal'] += float(_lt.item())
        _, _G, _, _, _, _ = _tgl(_x, prompt_len=64, targets=_y)
        _g_mean_norms.append(float(_G.float().mean(dim=(0, 1)).norm().item()))
        _Gs = _torch.roll(_G, shifts=1, dims=0)
        _gs, _, _C = _tgl._build_training_trajectory(_Gs, N=_N, prompt_len=64)
        _hm, _cr, _sr, _ = _tgl.generator.forward_lower(_x, use_cache=False)
        _hus, _ = _tgl.generator.forward_upper(_hm, _cr, _sr, g_seq=_gs, use_cache=False)
        _lsw = _tgl.generator.lm_head(_hus)
        _losses['cross_swap'] += float(_F.cross_entropy(_lsw[:, 63:, :].reshape(-1, _lsw.size(-1)), _y[:, 63:].reshape(-1)).item())

        _hu, _ = _tgl.generator.forward_upper(_hm, _cr, _sr, g_seq=None, use_cache=False)
        _H = _tgl._pool_chunk_states(_hu, c_start=64, c_end=_N, K=8, C=_C).float()
        _H_c = _H - _H.mean(dim=(0, 1), keepdim=True)
        _gn = _F.normalize(_tgl.forecasting_head(_G).float(), dim=-1)
        _hn = _F.normalize(_H_c, dim=-1)
        _gsim = _gn.reshape(_B * 8, -1) @ _hn.reshape(_B * 8, -1).T
        _g_acc += float((_gsim.argmax(dim=-1) == _torch.arange(_B * 8, device=_dev)).float().mean().item())
        _tsim = _torch.bmm(_gn, _hn.transpose(1, 2))
        _t_acc += float((_tsim.argmax(dim=-1) == _torch.arange(8, device=_dev)).float().mean().item())
        if len(_G_all) < 8:
            _G_all.append(_G.float().cpu())
            _H_all.append(_hu[:, 64:].float().cpu())
            _Gn = _F.normalize(_G.float(), dim=-1)
            _cm = _torch.bmm(_Gn, _Gn.transpose(1, 2))
            _eye = _torch.eye(8, device=_dev).bool().unsqueeze(0)
            _cos_all.append(float(_cm.masked_select(~_eye).mean().item()))

_nb = len(_batches)
_ppls = {k: _math.exp(v / _nb) for k, v in _losses.items()}
print(f"Gatekeeper v2 TGL | Norm: {_ppls['normal']:.2f} | Zero: {_ppls['zero']:.2f} | Rand: {_ppls['random']:.2f} | "
      f"Shuf: {_ppls['shuffle']:.2f} | CrossSwap: {_ppls['cross_swap']:.2f}")
print(f"G_mean_norm: {sum(_g_mean_norms)/len(_g_mean_norms):.3f} | OffCos: {sum(_cos_all)/len(_cos_all):+.3f} | "
      f"Global@1: {100*_g_acc/_nb:.1f}% | InSeqTemp@1: {100*_t_acc/_nb:.1f}% | "
      f"WpRank: {_rank(_torch.cat(_G_all)):.1f} | GenRank: {_rank(_torch.cat(_H_all)[:, ::16]):.1f}")

_pairs = [
    ("In a surprising turn of events, the technology company announced today that",
     "The latest medical study published in the journal revealed a new cancer treatment"),
    ("Wall Street investors reacted sharply after the central bank raised interest rates",
     "In the final minutes of the championship football match, the striker sprinted"),
    ("During the medieval period, European monarchies consolidated power through",
     "To prepare the traditional Italian pasta sauce, first heat olive oil in a large pan"),
]
for _pi, (_pA, _pB) in enumerate(_pairs):
    _idA = _torch.tensor([_tok.encode(_pA)], device=_dev)
    _idB = _torch.tensor([_tok.encode(_pB)], device=_dev)
    _GB = _tgl.encode_prompt_waypoints(_idB)
    _to, _ = _tgl.generate(_idA, max_new_tokens=64, greedy=True)
    _ti, _ = _tgl.generate(_idA, max_new_tokens=64, greedy=True, intervention_spec={'G_target': _GB, 'swap_from_k': 0})
    print(f"\\n=== STEERING PAIR {_pi+1} ===")
    print("ORIG:", _tok.decode(_to[0].tolist()))
    print("INTV:", _tok.decode(_ti[0].tolist()))"""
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
            '--dataset', 'openwebtext-10',
            '--max_seq_len', '1024',
            '--prompt_len', '128',
            '--epochs', '1',
            '--batch_size', str(BATCH_SIZE),
            '--accumulate_steps', str(max(1, 64 // BATCH_SIZE)),
            '--lr', '3e-4',
            '--compile',
            '--seed', str(seed),
        ]
        if mtype == 'tgl_modern':
            extra += [
                '--symbiosis_mode', 'uncond_sg',
                '--K', '8',
                '--lambda_fore', '0.5',
                '--prompt_attn_drop_p', '0.20',
                '--train_windows', '2',
                '--min_prompt_len', '64',
                '--max_prompt_len', '192',
            ]
        if OWT_MAX_TOKENS is not None:
            extra += ['--max_tokens', str(OWT_MAX_TOKENS)]
        run_train_job(f'main_1024/{preset}_seed{seed}', extra)"""
        ),
        code_cell(
            """# Cell 7: Phase D — Pretrained 1.5B Modern LLM (Full 28L, Pruned 14L+LoRA, Pruned 14L+TGL)
def run_llm_job(run_name: str, extra_args: list):
    local_out = f'/content/tgl_work/checkpoints/{run_name}'
    drive_out = f'{PERSIST_DIR}/checkpoints/{run_name}'
    os.makedirs(local_out, exist_ok=True)
    os.makedirs(drive_out, exist_ok=True)
    if os.path.exists(os.path.join(drive_out, 'llm_adapter_metrics.json')):
        print(f'[SKIP] {run_name} already completed and synced to Drive.')
        return
    cmd = [
        sys.executable, '-u', 'train_llm_adapter.py',
        '--output_dir', local_out,
        '--drive_sync_dir', drive_out,
    ] + extra_args
    print(f"\\n[RUN] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end='', flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

run_llm_job('llm_full28_zeroshot', [
    '--base_model', BASE_LLM, '--dataset', 'wikitext103',
    '--max_seq_len', '1024', '--prompt_len', '128',
    '--disable_tgl', '--eval_only', '--max_tokens', '15000000', '--batch_size', '4',
])
run_llm_job('llm_pruned50_lora', [
    '--base_model', BASE_LLM, '--dataset', 'wikitext103',
    '--max_seq_len', '1024', '--prompt_len', '128',
    '--keep_layers', '14', '--use_lora', '--disable_tgl',
    '--epochs', '1', '--max_tokens', '15000000', '--batch_size', '4', '--accumulate_steps', '4',
    '--save_every_steps', '250', '--save_every_minutes', str(SAVE_EVERY_MINUTES),
])
run_llm_job('llm_pruned50_tgl', [
    '--base_model', BASE_LLM, '--dataset', 'wikitext103',
    '--max_seq_len', '1024', '--prompt_len', '128',
    '--keep_layers', '14', '--use_lora', '--K', '8', '--lambda_fore', '0.5',
    '--epochs', '1', '--max_tokens', '15000000', '--batch_size', '4', '--accumulate_steps', '4',
    '--save_every_steps', '250', '--save_every_minutes', str(SAVE_EVERY_MINUTES),
])"""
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
        code_cell(
            """# Cell 8b: Fast 20-Second E4 Real Test-Set Update & Consolidated Paper Summary
# Run AFTER Cell 7 & Cell 8 (does NOT re-run the 1.5h E1-E3 suite!)
import glob

seed_eval = SEEDS[0]
def _best_tgl_ckpt() -> str:
    d_name = f'{PERSIST_DIR}/checkpoints/main_1024/{PREFIX}12L_tgl_seed{seed_eval}'
    p_drive = os.path.join(d_name, 'best_model_tgl_modern.pt')
    p_local = f'/content/tgl_work/checkpoints/main_1024/{PREFIX}12L_tgl_seed{seed_eval}/openwebtext-10/best_model_tgl_modern.pt'
    return p_local if os.path.exists(p_local) else p_drive

results_json_drive = f'{PERSIST_DIR}/results/icml_eval_results.json'
subprocess.run([
    sys.executable, '-u', 'eval_icml_suite.py',
    '--e4_only',
    '--tier', SCALE_TIER,
    '--ckpt_tgl', _best_tgl_ckpt(),
    '--dataset', 'openwebtext-10',
    '--max_tokens', str(OWT_MAX_TOKENS or 300_000_000),
    '--out_json', results_json_drive,
], check=True)

subprocess.run([
    sys.executable, 'scripts/populate_paper_tables.py',
    '--metrics_glob', f'{PERSIST_DIR}/checkpoints/**/*.json',
    '--eval_json', results_json_drive,
    '--out_tex', f'{PERSIST_DIR}/results/generated_tables_snippet.tex',
], check=True)

print("\\n================ CONSOLIDATED PAPER SUMMARY ================")
for qname in ('llm_full28_zeroshot', 'llm_pruned50_lora', 'llm_pruned50_tgl'):
    qp = f'{PERSIST_DIR}/checkpoints/{qname}/llm_adapter_metrics.json'
    if os.path.exists(qp):
        qd = json.load(open(qp))
        print(f"[Phase D] {qname:20s} | Params: {qd.get('total_params', 0)/1e9:.2f}B (train {qd.get('trainable_params', 0)/1e6:.1f}M) | Test PPL: {qd.get('test_ppl', float('nan')):.3f} | VRAM: {qd.get('peak_vram_gb', 0):.2f} GB")

res = json.load(open(results_json_drive))
print("\\n[Phase E - E1 B=8 L=2048]")
for m, d in res.get('E1_efficiency', {}).items():
    r8 = d.get('runs', {}).get('B8_L2048', {})
    print(f"  {m:14s} | KV: {r8.get('kv_cache_fp16_mb', 0):.1f} MB | MFLOPs/tok: {d.get('mflops_per_tok', 0):.1f} | tok/s: {r8.get('tokens_per_sec_total', 0):.1f} | Plan%: {r8.get('planner_wall_pct', 0):.2f}% | VRAM: {r8.get('peak_vram_gb', 0):.2f} GB")

print("\\n[Phase E - E2 L=2048 & Failure Taxonomy]")
for m, d in res.get('E2_long_context', {}).get('models', {}).items():
    m2k = d.get('milestones', {}).get('2048', {})
    print(f"  {m:14s} | Rep4: {m2k.get('rep4_mean', 0):.2f}% | Dist2: {m2k.get('distinct2_mean', 0):.3f} | LSC: {d['lsc']['mean']:.4f} {d['lsc']['ci95']} | GSC: {d['gsc']['mean']:.4f} {d['gsc']['ci95']} | Tax: {d.get('failure_taxonomy_pct')}")
print("  Paired tests:", json.dumps(res.get('E2_long_context', {}).get('paired_tests', {}), indent=2))
print("\\n[Phase E - E4 Real Test Diagnostics]")
print(json.dumps(res.get('E4_diagnostics', {}), indent=2))"""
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
