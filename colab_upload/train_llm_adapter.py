import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import argparse
import json
import math
import time
from typing import Optional

import shutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from models.llm_tgl_adapter import PretrainedLLMTGLAdapter
from train import atomic_copy_to_dir


class TokenChunkDataset(Dataset):
    """Deterministic contiguous chunk dataset using the target HF LLM tokenizer."""

    def __init__(self, token_ids: list, max_seq_len: int = 1024):
        self.token_ids = token_ids
        self.max_seq_len = max_seq_len
        self.num_chunks = max(0, (len(token_ids) - 1) // max_seq_len)

    def __len__(self):
        return self.num_chunks

    def __getitem__(self, idx: int):
        start = idx * self.max_seq_len
        chunk = self.token_ids[start : start + self.max_seq_len + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def _encode_lines_chunked(tokenizer, lines, max_tokens: Optional[int] = None) -> list:
    ids: list = []
    batch: list = []
    for line in lines:
        if line:
            batch.append(line)
        if len(batch) >= 256:
            ids.extend(tokenizer.encode("\n".join(batch) + "\n", add_special_tokens=False))
            batch.clear()
            if max_tokens is not None and len(ids) >= max_tokens:
                return ids[:max_tokens]
    if batch:
        ids.extend(tokenizer.encode("\n".join(batch) + "\n", add_special_tokens=False))
    if max_tokens is not None:
        return ids[:max_tokens]
    return ids


def load_hf_splits(tokenizer, dataset_name: str, max_seq_len: int, max_tokens: int = 20_000_000):
    from datasets import load_dataset

    os.makedirs("data", exist_ok=True)
    if dataset_name == "wikitext103":
        cache_path = os.path.join("data", f"qwen_wt103_{max_tokens // 1_000_000}m.pt")
        if os.path.exists(cache_path):
            print(f"[Cache] Loading tokenized Qwen WikiText-103 from {cache_path}...", flush=True)
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            train_ids, val_ids, test_ids = cached["train"], cached["val"], cached["test"]
        else:
            print("Tokenizing WikiText-103 train/validation/test splits in chunks...", flush=True)
            ds_train = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
            ds_val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
            ds_test = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
            train_ids = _encode_lines_chunked(tokenizer, ds_train["text"], max_tokens=max_tokens)
            val_ids = _encode_lines_chunked(tokenizer, ds_val["text"], max_tokens=None)
            test_ids = _encode_lines_chunked(tokenizer, ds_test["text"], max_tokens=None)
            tmp_cache = cache_path + ".tmp"
            torch.save({"train": train_ids, "val": val_ids, "test": test_ids}, tmp_cache)
            os.replace(tmp_cache, cache_path)
            print(f"[Cache] Saved Qwen WikiText-103 cache to {cache_path} ({len(train_ids):,} train tokens).", flush=True)
    else:
        data_files = [f"hf://datasets/Skylion007/openwebtext/plain_text/train-{i:05d}-of-00080.parquet" for i in range(2)]
        ds = load_dataset("parquet", data_files=data_files, split="train")
        eos = tokenizer.eos_token_id or 0
        all_ids = []
        for item in ds:
            all_ids.extend(tokenizer.encode(item["text"], add_special_tokens=False))
            all_ids.append(eos)
            if len(all_ids) >= max_tokens:
                break
        n = len(all_ids)
        val_sz = max(max_seq_len + 2, int(0.05 * n))
        test_sz = max(max_seq_len + 2, int(0.05 * n))
        train_ids = all_ids[: -(val_sz + test_sz)]
        val_ids = all_ids[-(val_sz + test_sz) : -test_sz]
        test_ids = all_ids[-test_sz:]

    return (
        TokenChunkDataset(train_ids, max_seq_len),
        TokenChunkDataset(val_ids, max_seq_len),
        TokenChunkDataset(test_ids, max_seq_len),
    )


@torch.no_grad()
def eval_split_ppl(model: PretrainedLLMTGLAdapter, loader: DataLoader, device: torch.device, prompt_len: int, dtype: torch.dtype):
    model.eval()
    total_loss = 0.0
    steps = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda" and dtype != torch.float32)):
            _, _, _, loss_text, _, _ = model(x, prompt_len=prompt_len, targets=y)
        total_loss += float(loss_text.item())
        steps += 1
    avg_loss = total_loss / max(1, steps)
    return {"loss": avg_loss, "perplexity": math.exp(min(avg_loss, 20.0))}


def main():
    parser = argparse.ArgumentParser(description="Train Pretrained LLM + TGL Planner Adapter")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--dataset", type=str, default="wikitext103", choices=["wikitext103", "openwebtext-10"])
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--prompt_len", type=int, default=128)
    parser.add_argument("--K", type=int, default=16)
    parser.add_argument("--planner_layers", type=int, default=2)
    parser.add_argument("--keep_layers", type=int, default=None, help="Set to e.g. 14 on 28L Qwen2.5-1.5B for 50%% KV-cache")
    parser.add_argument("--freeze_backbone", action="store_true", default=True)
    parser.add_argument("--unfreeze_backbone", action="store_true")
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--disable_tgl", action="store_true", help="Disable TGL planner/FiLM for baseline Full or Pruned+LoRA runs")
    parser.add_argument("--eval_only", action="store_true", help="Skip training and evaluate held-out test split directly")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--accumulate_steps", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lambda_fore", type=float, default=0.1)
    parser.add_argument("--lambda_bound", type=float, default=0.05)
    parser.add_argument("--max_tokens", type=int, default=20_000_000)
    parser.add_argument("--output_dir", type=str, default="checkpoints/llm_adapter")
    parser.add_argument("--drive_sync_dir", type=str, default=None, help="Persistent Drive folder to mirror LLM adapter checkpoints")
    parser.add_argument("--save_every_steps", type=int, default=250)
    parser.add_argument("--save_every_minutes", type=float, default=15.0)
    parser.add_argument("--restart_fresh", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    train_ds, val_ds, test_ds = load_hf_splits(tokenizer, args.dataset, args.max_seq_len, max_tokens=args.max_tokens)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = PretrainedLLMTGLAdapter(
        base_model_name=args.base_model,
        K=args.K,
        planner_layers=args.planner_layers,
        keep_layers=args.keep_layers,
        freeze_backbone=not args.unfreeze_backbone,
        use_lora=args.use_lora,
        disable_tgl=args.disable_tgl,
        torch_dtype=dtype,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for p in trainable)
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} (disable_tgl={args.disable_tgl}, use_lora={args.use_lora})", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)
    best_val_ppl = float("inf")
    best_path = os.path.join(args.output_dir, "best_llm_tgl_adapter.pt")
    latest_path = os.path.join(args.output_dir, "latest_llm_tgl_adapter.pt")

    if not args.eval_only:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
        steps_per_epoch = max(1, len(train_ds) // args.batch_size)
        total_steps = max(1, (steps_per_epoch // args.accumulate_steps) * args.epochs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

        start_epoch = 1
        resume_step = 0
        if not args.restart_fresh and args.drive_sync_dir:
            for fname in ("latest_llm_tgl_adapter.pt", "best_llm_tgl_adapter.pt"):
                lp = os.path.join(args.output_dir, fname)
                dp = os.path.join(args.drive_sync_dir, fname)
                if not os.path.exists(lp) and os.path.exists(dp):
                    print(f"[Drive Restore] Restoring {dp} -> {lp}", flush=True)
                    shutil.copy2(dp, lp)

        if not args.restart_fresh and os.path.exists(latest_path):
            ckpt = torch.load(latest_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt and ckpt["scheduler_state_dict"] is not None:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            best_val_ppl = ckpt.get("best_val_ppl", float("inf"))
            saved_step = ckpt.get("step", -1)
            if saved_step == -1:
                start_epoch = ckpt["epoch"] + 1
                resume_step = 0
            else:
                start_epoch = ckpt["epoch"]
                resume_step = saved_step + 1
            print(f"[Resume] Loaded LLM adapter state: Epoch {start_epoch}, Step {resume_step} (Best PPL: {best_val_ppl:.4f})", flush=True)

        def _save_adapter_state(cur_epoch: int, cur_step: int, is_best: bool = False):
            state = {
                "epoch": cur_epoch,
                "step": cur_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_ppl": best_val_ppl,
                "args": vars(args),
            }
            tmp = latest_path + ".tmp"
            torch.save(state, tmp)
            os.replace(tmp, latest_path)
            atomic_copy_to_dir(latest_path, args.drive_sync_dir)
            if is_best:
                tmp_b = best_path + ".tmp"
                torch.save(state, tmp_b)
                os.replace(tmp_b, best_path)
                atomic_copy_to_dir(best_path, args.drive_sync_dir)

        last_save_time = time.time()
        for epoch in range(start_epoch, args.epochs + 1):
            gen = torch.Generator().manual_seed(args.seed + epoch)
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=gen)
            model.train()
            t0 = time.time()
            optimizer.zero_grad(set_to_none=True)
            cur_resume = resume_step if epoch == start_epoch else 0
            last_done_step = cur_resume - 1
            total_epoch_steps = len(train_loader)
            try:
                for step, (x, y) in enumerate(train_loader):
                    if step < cur_resume:
                        continue
                    x, y = x.to(device), y.to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda" and dtype != torch.float32)):
                        _, _, _, loss_text, loss_fore, loss_bound = model(x, prompt_len=args.prompt_len, targets=y)
                        loss = (loss_text + args.lambda_fore * loss_fore + args.lambda_bound * loss_bound) / args.accumulate_steps
                    loss.backward()
                    if (step + 1) % args.accumulate_steps == 0 or (step + 1) == total_epoch_steps:
                        nn.utils.clip_grad_norm_(trainable, 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                    if step % 50 == 0 or (step + 1) == total_epoch_steps:
                        elapsed = max(1e-6, time.time() - t0)
                        sps = (step - cur_resume + 1) / elapsed
                        vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                        print(
                            f"  [Epoch {epoch} Step {step+1:5d}/{total_epoch_steps}] "
                            f"Text: {float(loss_text.item()):.4f} | Fore: {float(loss_fore.item()):.4f} | "
                            f"Speed: {sps:.2f} steps/s | VRAM: {vram:.2f} GB",
                            flush=True,
                        )

                    last_done_step = step
                    s_trig = args.save_every_steps > 0 and (step + 1) % args.save_every_steps == 0
                    t_trig = args.save_every_minutes > 0 and (time.time() - last_save_time) >= args.save_every_minutes * 60.0
                    if s_trig or t_trig:
                        _save_adapter_state(epoch, step, is_best=False)
                        last_save_time = time.time()
                        print(f"  [LLM Checkpoint] Saved Epoch {epoch} Step {step+1}", flush=True)
            except KeyboardInterrupt:
                if last_done_step >= cur_resume:
                    print("\n[Interrupt] Saving LLM adapter recovery checkpoint...", flush=True)
                    _save_adapter_state(epoch, last_done_step, is_best=False)
                raise

            val_metrics = eval_split_ppl(model, val_loader, device, args.prompt_len, dtype)
            print(f"Epoch {epoch} ({time.time() - t0:.1f}s) | Val PPL: {val_metrics['perplexity']:.4f}", flush=True)
            is_best = val_metrics["perplexity"] < best_val_ppl
            if is_best:
                best_val_ppl = val_metrics["perplexity"]
            _save_adapter_state(epoch, -1, is_best=is_best)

        if os.path.exists(best_path):
            ckpt = torch.load(best_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])

    test_metrics = eval_split_ppl(model, test_loader, device, args.prompt_len, dtype)
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    summary = {
        "base_model": args.base_model,
        "keep_layers": args.keep_layers,
        "disable_tgl": args.disable_tgl,
        "use_lora": args.use_lora,
        "eval_only": args.eval_only,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "best_val_ppl": best_val_ppl,
        "test_ppl": test_metrics["perplexity"],
        "peak_vram_gb": peak_vram,
    }
    summary_path = os.path.join(args.output_dir, "llm_adapter_metrics.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    atomic_copy_to_dir(summary_path, args.drive_sync_dir)
    print("Final LLM Adapter Summary:", summary, flush=True)


if __name__ == "__main__":
    main()
