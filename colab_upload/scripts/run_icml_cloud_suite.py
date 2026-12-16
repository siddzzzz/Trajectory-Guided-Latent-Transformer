import argparse
import os
import subprocess
import sys
from typing import List


def _run_cmd(cmd: List[str], dry_run: bool):
    printable = " ".join(cmd)
    print(f"\n[CMD] {printable}")
    if not dry_run:
        subprocess.run(cmd, check=True)


def phase_ablation_symbiosis(py: str, dry_run: bool, seeds: List[int]):
    """Phase A: 4-way Symbiosis Ablation on WikiText-103 held-out test split (82M, L=512)."""
    modes = ["none", "no_sg", "ema", "cond_sg", "uncond_sg"]
    for mode in modes:
        for seed in seeds:
            ckpt_dir = f"checkpoints/icml/ablation_symbiosis/{mode}_seed{seed}"
            metrics_file = f"checkpoints/icml/ablation_symbiosis/metrics_{mode}_seed{seed}.json"
            cmd = [
                py, "train.py",
                "--model_type", "tgl_modern",
                "--preset", "82M_ablation_tgl",
                "--symbiosis_mode", mode,
                "--dataset", "wikitext103",
                "--max_seq_len", "512",
                "--prompt_len", "64",
                "--K", "8",
                "--epochs", "5",
                "--batch_size", "16",
                "--accumulate_steps", "4",
                "--lr", "3e-4",
                "--precision", "bf16",
                "--seed", str(seed),
                "--checkpoint_dir", ckpt_dir,
                "--metrics_file", metrics_file,
                "--eval_test",
                "--restart_fresh",
            ]
            _run_cmd(cmd, dry_run)


def phase_ablation_granularity(py: str, dry_run: bool, seeds: List[int]):
    """Phase B: Granularity K and Chunk-Horizon Invariance on WikiText-103 (L in {512, 1024})."""
    configs = [
        (512, 4),   # C ~ 112
        (512, 8),   # C ~ 56
        (512, 16),  # C ~ 28
        (1024, 8),  # C ~ 112
        (1024, 16), # C ~ 56
        (1024, 32), # C ~ 28
    ]
    for seq_len, k_val in configs:
        for seed in seeds:
            ckpt_dir = f"checkpoints/icml/ablation_granularity/L{seq_len}_K{k_val}_seed{seed}"
            metrics_file = f"checkpoints/icml/ablation_granularity/metrics_L{seq_len}_K{k_val}_seed{seed}.json"
            cmd = [
                py, "train.py",
                "--model_type", "tgl_modern",
                "--preset", "82M_ablation_tgl",
                "--symbiosis_mode", "uncond_sg",
                "--dataset", "wikitext103",
                "--max_seq_len", str(seq_len),
                "--prompt_len", "64",
                "--K", str(k_val),
                "--epochs", "5",
                "--batch_size", "16" if seq_len == 512 else "8",
                "--accumulate_steps", "4" if seq_len == 512 else "8",
                "--lr", "3e-4",
                "--precision", "bf16",
                "--seed", str(seed),
                "--checkpoint_dir", ckpt_dir,
                "--metrics_file", metrics_file,
                "--eval_test",
                "--restart_fresh",
            ]
            _run_cmd(cmd, dry_run)


def phase_main_1024(py: str, dry_run: bool, seeds: List[int]):
    """Phase C: Controlled OpenWebText pretraining at L=1024 across all 4 models (~350M scale)."""
    presets = ["24L_standard", "12L_standard", "12L_wide_ffn", "12L_tgl"]
    for preset in presets:
        mtype = "tgl_modern" if "tgl" in preset else "baseline_modern"
        for seed in seeds:
            ckpt_dir = f"checkpoints/icml/main_1024/{preset}_seed{seed}"
            metrics_file = f"checkpoints/icml/main_1024/metrics_{preset}_seed{seed}.json"
            cmd = [
                py, "train.py",
                "--model_type", mtype,
                "--preset", preset,
                "--symbiosis_mode", "uncond_sg",
                "--dataset", "openwebtext-10",
                "--max_seq_len", "1024",
                "--prompt_len", "128",
                "--min_prompt_len", "32",
                "--max_prompt_len", "256",
                "--epochs", "3",
                "--batch_size", "8",
                "--accumulate_steps", "32",
                "--lr", "3e-4",
                "--precision", "bf16",
                "--compile",
                "--seed", str(seed),
                "--checkpoint_dir", ckpt_dir,
                "--metrics_file", metrics_file,
                "--eval_test",
                "--restart_fresh",
            ]
            _run_cmd(cmd, dry_run)


def phase_llm_adapter(py: str, dry_run: bool, base_model: str):
    """Phase D: Pretrained 1.5B Modern LLM + 50%-KV Pruned + TGL Planner Adapter track."""
    # Track 1: Full 28-layer reference eval / adapter
    cmd_full = [
        py, "train_llm_adapter.py",
        "--base_model", base_model,
        "--dataset", "openwebtext-10",
        "--max_seq_len", "1024",
        "--prompt_len", "128",
        "--K", "16",
        "--epochs", "3",
        "--output_dir", "checkpoints/icml/llm_full_tgl",
    ]
    _run_cmd(cmd_full, dry_run)

    # Track 2: 50%-KV pruned (14/28 layers) + TGL Planner Adapter
    cmd_pruned_tgl = [
        py, "train_llm_adapter.py",
        "--base_model", base_model,
        "--dataset", "openwebtext-10",
        "--max_seq_len", "1024",
        "--prompt_len", "128",
        "--K", "16",
        "--keep_layers", "14",
        "--use_lora",
        "--epochs", "3",
        "--output_dir", "checkpoints/icml/llm_pruned50_tgl",
    ]
    _run_cmd(cmd_pruned_tgl, dry_run)


def main():
    parser = argparse.ArgumentParser(description="ICML Cloud Training Orchestrator for TGL")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["ablation_symbiosis", "ablation_granularity", "main_1024", "llm_adapter", "all"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--base_llm", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without executing")
    args = parser.parse_args()

    os.makedirs("checkpoints/icml", exist_ok=True)
    py = sys.executable

    if args.phase in ("ablation_symbiosis", "all"):
        phase_ablation_symbiosis(py, args.dry_run, args.seeds)
    if args.phase in ("ablation_granularity", "all"):
        phase_ablation_granularity(py, args.dry_run, args.seeds)
    if args.phase in ("main_1024", "all"):
        phase_main_1024(py, args.dry_run, args.seeds)
    if args.phase in ("llm_adapter", "all"):
        phase_llm_adapter(py, args.dry_run, args.base_llm)


if __name__ == "__main__":
    main()
