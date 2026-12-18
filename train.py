import os
import sys
import time
import json
import math
import glob
import shutil
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from torch.amp import GradScaler, autocast

from models import BaselineTransformer, TGLTransformer, TGLTransformerV2, ModernBaselineLM, TGLModern, MODERN_PRESETS
from dataset import get_dataset_and_tokenizer

class ResumableRandomSampler(Sampler):
    def __init__(self, data_source, start_step=0, batch_size=1, drop_last=True):
        super().__init__()
        self.data_source = data_source
        self.start_step = start_step
        self.batch_size = batch_size
        self.drop_last = drop_last
        
    def __iter__(self):
        n = len(self.data_source)
        indices = torch.randperm(n).tolist()
        
        if self.drop_last:
            indices = indices[:(n // self.batch_size) * self.batch_size]
            
        if self.start_step > 0:
            skip_indices_count = self.start_step * self.batch_size
            if skip_indices_count < len(indices):
                indices = indices[skip_indices_count:]
            else:
                indices = []
            
        return iter(indices)
        
    def __len__(self):
        n = len(self.data_source)
        total_batches = n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)
        remaining_batches = max(0, total_batches - self.start_step)
        return remaining_batches * self.batch_size

def get_gpu_memory():
    """Returns current peak GPU memory in GB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024**3)
    return 0.0

def atomic_copy_to_dir(src_path: str, dst_dir: str, dst_filename: str = None):
    """Atomically mirrors a checkpoint or metrics file to a persistent folder (e.g. Google Drive)."""
    if not dst_dir or not os.path.exists(src_path):
        return
    os.makedirs(dst_dir, exist_ok=True)
    name = dst_filename or os.path.basename(src_path)
    dst_path = os.path.join(dst_dir, name)
    tmp_path = dst_path + ".tmp"
    shutil.copy2(src_path, tmp_path)
    try:
        os.replace(tmp_path, dst_path)
    except OSError:
        shutil.move(tmp_path, dst_path)


def restore_from_drive(checkpoint_dir: str, drive_sync_dir: str, model_type: str, metrics_file: str):
    """Restores latest/best checkpoints and metrics from Google Drive if missing locally (fresh VM)."""
    if not drive_sync_dir or not os.path.exists(drive_sync_dir):
        return
    os.makedirs(checkpoint_dir, exist_ok=True)
    for fname in (f"latest_checkpoint_{model_type}.pt", f"best_model_{model_type}.pt"):
        local_p = os.path.join(checkpoint_dir, fname)
        drive_p = os.path.join(drive_sync_dir, fname)
        if not os.path.exists(local_p) and os.path.exists(drive_p):
            print(f"[Drive Restore] Restoring {fname} from {drive_p} -> {local_p}")
            shutil.copy2(drive_p, local_p)
    if metrics_file:
        m_dir = os.path.dirname(metrics_file)
        if m_dir:
            os.makedirs(m_dir, exist_ok=True)
        drive_m = os.path.join(drive_sync_dir, os.path.basename(metrics_file))
        if not os.path.exists(metrics_file) and os.path.exists(drive_m):
            print(f"[Drive Restore] Restoring metrics {drive_m} -> {metrics_file}")
            shutil.copy2(drive_m, metrics_file)


def save_checkpoint(model, optimizer, scaler, epoch, best_val_perp, model_type, checkpoint_dir, is_best=False, drive_sync_dir=None):
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Handle DataParallel and torch.compile wrapped models
    actual_model = model.module if hasattr(model, 'module') else model
    if hasattr(actual_model, '_orig_mod'):
        actual_model = actual_model._orig_mod
    model_state = actual_model.state_dict()
    
    state = {
        'epoch': epoch,
        'step': -1, # indicates end of epoch
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'best_val_perp': best_val_perp
    }
    
    # Save latest atomically to prevent corruption on interruption
    latest_path = os.path.join(checkpoint_dir, f"latest_checkpoint_{model_type}.pt")
    temp_latest_path = latest_path + ".tmp"
    torch.save(state, temp_latest_path)
    os.replace(temp_latest_path, latest_path)
    atomic_copy_to_dir(latest_path, drive_sync_dir)
    
    # Save best atomically if applicable
    if is_best:
        best_path = os.path.join(checkpoint_dir, f"best_model_{model_type}.pt")
        temp_best_path = best_path + ".tmp"
        torch.save(state, temp_best_path)
        os.replace(temp_best_path, best_path)
        atomic_copy_to_dir(best_path, drive_sync_dir)
        print(f" Saved new BEST model checkpoint to {best_path}")

def load_checkpoint(model, optimizer, scaler, model_type, checkpoint_dir):
    latest_path = os.path.join(checkpoint_dir, f"latest_checkpoint_{model_type}.pt")
    if os.path.exists(latest_path):
        print(f"Found existing checkpoint at {latest_path}. Resuming training...")
        try:
            checkpoint = torch.load(latest_path, map_location=next(model.parameters()).device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if scaler is not None and checkpoint['scaler_state_dict'] is not None:
                scaler.load_state_dict(checkpoint['scaler_state_dict'])
            epoch = checkpoint['epoch']
            step = checkpoint.get('step', -1)
            best_val_perp = checkpoint['best_val_perp']
            
            # If the checkpoint is from the end of an epoch, increment epoch and reset step
            if step == -1:
                epoch += 1
                step = None
                print(f"Resumed from completed epoch. Starting Epoch {epoch} (Previous Best Perplexity: {best_val_perp:.4f})")
            else:
                print(f"Resumed from intermediate step {step} of Epoch {epoch} (Previous Best Perplexity: {best_val_perp:.4f})")
                
            return epoch, step, best_val_perp, checkpoint
        except Exception as e:
            print(f"\n[Error] Failed to load checkpoint: {e}")
            print("The checkpoint file appears to be corrupted, incomplete, or incompatible.")
            print("If you want to start fresh, please use the --restart_fresh flag or delete the checkpoint file.")
            print("Training aborted to prevent running with unintended random weights.\n")
            raise e
    print("No checkpoint found. Starting from scratch.")
    return 1, None, float('inf'), None

def train_one_epoch(model, dataloader, optimizer, scheduler, scaler, device, model_type, prompt_len, accumulate_steps, save_every_steps=None, save_every_minutes=15.0, keep_last_checkpoints=2, drive_sync_dir=None, metrics_every_steps=1000, checkpoint_dir=None, epoch=1, best_val_perp=float('inf'), precision_mode='fp16', next_step=0, checkpoint=None, metrics_history=None, metrics_file=None, lambda_fore=0.1, lambda_bound=0.05, min_prompt_len=None, max_prompt_len=None, max_steps_this_epoch=None):
    model.train()
    
    # Initialize or restore metrics
    total_loss = 0.0
    total_loss_text = 0.0
    total_loss_fore = 0.0
    total_loss_bound = 0.0
    step_metrics = []
    
    if checkpoint is not None:
        total_loss = checkpoint.get('total_loss', 0.0)
        total_loss_text = checkpoint.get('total_loss_text', 0.0)
        total_loss_fore = checkpoint.get('total_loss_fore', 0.0)
        total_loss_bound = checkpoint.get('total_loss_bound', 0.0)
        step_metrics = checkpoint.get('step_metrics', [])
        avg_loss = total_loss / next_step if next_step > 0 else 0.0
        print(f"  [Resumption] Restored running loss totals (Avg Loss: {avg_loss:.4f}) and {len(step_metrics)} step metrics from checkpoint.")
        
    start_time = time.time()
    last_save_time = time.time()
    optimizer.zero_grad(set_to_none=True)

    def _save_intermediate(cur_step: int, reason: str):
        if not checkpoint_dir:
            return
        os.makedirs(checkpoint_dir, exist_ok=True)
        inter_path = os.path.join(checkpoint_dir, f"checkpoint_epoch{epoch}_step{cur_step+1}_{model_type}.pt")
        actual_model = model.module if hasattr(model, 'module') else model
        if hasattr(actual_model, '_orig_mod'):
            actual_model = actual_model._orig_mod
        state = {
            'epoch': epoch,
            'step': cur_step,
            'model_state_dict': actual_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
            'best_val_perp': best_val_perp,
            'total_loss': total_loss,
            'total_loss_text': total_loss_text,
            'total_loss_fore': total_loss_fore,
            'total_loss_bound': total_loss_bound,
            'step_metrics': step_metrics
        }
        temp_inter_path = inter_path + ".tmp"
        torch.save(state, temp_inter_path)
        os.replace(temp_inter_path, inter_path)

        latest_path = os.path.join(checkpoint_dir, f"latest_checkpoint_{model_type}.pt")
        temp_latest_path = latest_path + ".tmp"
        torch.save(state, temp_latest_path)
        os.replace(temp_latest_path, latest_path)
        atomic_copy_to_dir(latest_path, drive_sync_dir)
        if metrics_file and os.path.exists(metrics_file):
            atomic_copy_to_dir(metrics_file, drive_sync_dir)
        print(f"\n  [>>> Saved intermediate checkpoint ({reason}): {os.path.basename(inter_path)} + updated latest <<<]\n")

        step_checkpoints = sorted(
            glob.glob(os.path.join(checkpoint_dir, f"checkpoint_epoch*_step*_{model_type}.pt")),
            key=lambda x: os.path.getmtime(x)
        )
        while len(step_checkpoints) > max(1, keep_last_checkpoints):
            oldest = step_checkpoints.pop(0)
            try:
                os.remove(oldest)
            except Exception:
                pass

    last_completed_step_in_loop = next_step - 1
    try:
        for step, (x, y) in enumerate(dataloader, start=next_step):
            if max_steps_this_epoch is not None and (step - next_step) >= max_steps_this_epoch:
                break
            x, y = x.to(device), y.to(device)
            cur_prompt_len = prompt_len
            if min_prompt_len is not None and max_prompt_len is not None and max_prompt_len > min_prompt_len:
                cur_prompt_len = int(torch.randint(min_prompt_len, max_prompt_len + 1, (1,)).item())

            if precision_mode == 'bf16':
                dtype = torch.bfloat16
            elif precision_mode == 'fp16':
                dtype = torch.float16
            else:
                dtype = torch.float32

            with autocast(device_type='cuda' if 'cuda' in device.type else 'cpu', dtype=dtype, enabled=(precision_mode != 'fp32')):
                if model_type in ('baseline', 'baseline_modern'):
                    logits, loss = model(x, targets=y)
                    loss = loss.mean()
                    loss_text = loss
                    loss_fore = torch.tensor(0.0, device=device)
                    loss_bound = torch.tensor(0.0, device=device)
                else:
                    logits, G, boundary_logits, loss_text, loss_fore, loss_bound = model(x, cur_prompt_len, targets=y)
                    loss_text = loss_text.mean()
                    loss_fore = loss_fore.mean()
                    loss_bound = loss_bound.mean()
                    loss = loss_text + lambda_fore * loss_fore + lambda_bound * loss_bound
                loss = loss / accumulate_steps

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item() * accumulate_steps
            total_loss_text += loss_text.item()
            total_loss_fore += loss_fore.item()
            total_loss_bound += loss_bound.item()

            if (step + 1) % accumulate_steps == 0 or (step + 1) == len(dataloader):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                actual_model = model.module if hasattr(model, 'module') else model
                if hasattr(actual_model, '_orig_mod'):
                    actual_model = actual_model._orig_mod
                if hasattr(actual_model, 'update_ema') and (model_type == 'tgl' or getattr(actual_model, 'symbiosis_mode', None) == 'ema'):
                    actual_model.update_ema()

            if step % 10 == 0:
                steps_processed = step + 1
                current_loss = total_loss / steps_processed
                text_l = total_loss_text / steps_processed
                fore_l = total_loss_fore / steps_processed
                bound_l = total_loss_bound / steps_processed

                gpu_mem = get_gpu_memory()
                steps_run_this_session = step - next_step + 1
                elapsed = time.time() - start_time
                steps_per_sec = steps_run_this_session / elapsed if elapsed > 0 else 0.0

                print(f"  [Step {step:6d}/{len(dataloader) + next_step}] Loss: {current_loss:.4f} | "
                      f"Text: {text_l:.4f} | Fore: {fore_l:.4f} | Bound: {bound_l:.4f} | "
                      f"Speed: {steps_per_sec:.2f} steps/s | VRAM: {gpu_mem:.2f} GB")

            if metrics_every_steps is not None and (step + 1) % metrics_every_steps == 0:
                steps_processed = step + 1
                current_loss = total_loss / steps_processed
                text_l = total_loss_text / steps_processed
                fore_l = total_loss_fore / steps_processed
                bound_l = total_loss_bound / steps_processed
                gpu_mem = get_gpu_memory()

                step_metrics.append({
                    'step': step,
                    'loss': current_loss,
                    'text_loss': text_l,
                    'forecasting_loss': fore_l,
                    'boundary_loss': bound_l,
                    'vram_gb': gpu_mem
                })

                if metrics_history is not None and metrics_file is not None:
                    epoch_log = {
                        'epoch': epoch,
                        'model_type': model_type,
                        'train_loss': current_loss,
                        'train_text_loss': text_l,
                        'train_forecasting_loss': fore_l,
                        'train_boundary_loss': bound_l,
                        'val_loss': None,
                        'val_text_loss': None,
                        'val_perplexity': None,
                        'epoch_time_sec': time.time() - start_time,
                        'step_metrics': step_metrics
                    }
                    found = False
                    for idx, entry in enumerate(metrics_history):
                        if entry.get('epoch') == epoch and entry.get('model_type') == model_type:
                            metrics_history[idx] = epoch_log
                            found = True
                            break
                    if not found:
                        metrics_history.append(epoch_log)

                    temp_metrics_file = metrics_file + ".tmp"
                    with open(temp_metrics_file, 'w') as f:
                        json.dump(metrics_history, f, indent=4)
                    os.replace(temp_metrics_file, metrics_file)
                    atomic_copy_to_dir(metrics_file, drive_sync_dir)
                    print(f"  [Metrics] Saved intermediate metrics to {metrics_file} at step {step+1}")

            last_completed_step_in_loop = step
            step_trigger = (save_every_steps is not None and save_every_steps > 0 and (step + 1) % save_every_steps == 0)
            time_trigger = (save_every_minutes is not None and save_every_minutes > 0 and (time.time() - last_save_time) >= save_every_minutes * 60.0)
            if step_trigger or time_trigger:
                reason = f"step {step+1}" if step_trigger else f"time {save_every_minutes:.1f}m"
                _save_intermediate(step, reason)
                last_save_time = time.time()
    except KeyboardInterrupt:
        if last_completed_step_in_loop >= next_step:
            print("\n[Interrupt] Saving emergency recovery checkpoint before exiting...")
            _save_intermediate(last_completed_step_in_loop, "interrupt")
        raise
                
    num_steps = max(1, (step + 1) if 'step' in locals() else len(dataloader) + next_step)
    return {
        'loss': total_loss / num_steps,
        'text_loss': total_loss_text / num_steps,
        'forecasting_loss': total_loss_fore / num_steps,
        'boundary_loss': total_loss_bound / num_steps,
        'step_metrics': step_metrics
    }

@torch.no_grad()
def evaluate_model(model, dataloader, device, model_type, prompt_len):
    model.eval()
    total_loss = 0.0
    total_loss_text = 0.0
    total_full_loss = 0.0
    has_full_loss = False

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)

        if model_type in ('baseline', 'baseline_modern'):
            logits, full_loss = model(x, targets=y)
            start_idx = max(0, min(prompt_len - 1, logits.size(1) - 1))
            loss_text = F.cross_entropy(
                logits[:, start_idx:, :].reshape(-1, logits.size(-1)),
                y[:, start_idx:].reshape(-1),
                ignore_index=-1,
            )
            total_full_loss += full_loss.mean().item()
            has_full_loss = True
        else:  # tgl, tgl_v2, tgl_modern
            _, _, _, loss_text, _, _ = model(x, prompt_len, targets=y)
            loss_text = loss_text.mean()

        loss = loss_text

        total_loss += loss.item()
        total_loss_text += loss_text.item()

    num_steps = len(dataloader)
    avg_loss_text = total_loss_text / num_steps
    perplexity = math.exp(avg_loss_text) if avg_loss_text < 20 else float('inf')

    result = {
        'loss': total_loss / num_steps,
        'text_loss': avg_loss_text,
        'perplexity': perplexity,
    }
    if has_full_loss:
        avg_full = total_full_loss / num_steps
        result['full_perplexity'] = math.exp(avg_full) if avg_full < 20 else float('inf')
    return result

def main(args):
    # Set random seed for reproducibility and deterministic resumption
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    if device.type == 'cuda':
        # Enable TensorFloat-32 (TF32) for fast float32 matrix multiplications
        torch.set_float32_matmul_precision('high')
        print("Enabled TensorFloat-32 (TF32) precision for matrix multiplications.")
        
    if args.preset:
        preset_cfg = MODERN_PRESETS[args.preset]
        explicit_flags = {tok.split("=")[0].lstrip("-") for tok in sys.argv[1:] if tok.startswith("--")}
        for k, v in preset_cfg.items():
            if k not in explicit_flags:
                if k == "num_kv_heads" and "num_heads" in explicit_flags:
                    continue
                setattr(args, k, v)
        print(f"Applied preset '{args.preset}' (preserving explicit CLI overrides): {preset_cfg}")

    # Load dataset (plus held-out test split when requested)
    if args.eval_test:
        train_dataset, val_dataset, test_dataset, tokenizer = get_dataset_and_tokenizer(
            dataset_name=args.dataset, max_seq_len=args.max_seq_len,
            force_char_tokenizer=args.force_char_tokenizer, return_test=True,
            max_tokens=args.max_tokens,
        )
    else:
        train_dataset, val_dataset, tokenizer = get_dataset_and_tokenizer(
            dataset_name=args.dataset, max_seq_len=args.max_seq_len,
            force_char_tokenizer=args.force_char_tokenizer,
            max_tokens=args.max_tokens,
        )
        test_dataset = None
    
    # Instantiate Model
    if args.model_type == 'baseline':
        model = BaselineTransformer(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            max_seq_len=args.max_seq_len,
            dropout=args.dropout
        ).to(device)
    elif args.model_type == 'baseline_modern':
        model = ModernBaselineLM(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            max_seq_len=args.max_seq_len,
            num_kv_heads=args.num_kv_heads,
            dropout=args.dropout
        ).to(device)
    elif args.model_type == 'tgl':
        model = TGLTransformer(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            max_seq_len=args.max_seq_len,
            K=args.K,
            dropout=args.dropout
        ).to(device)
    elif args.model_type == 'tgl_modern':
        model = TGLModern(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            max_seq_len=args.max_seq_len,
            K=args.K,
            planner_layers=args.planner_layers,
            num_kv_heads=args.num_kv_heads,
            dropout=args.dropout,
            symbiosis_mode=args.symbiosis_mode,
            prompt_attn_drop_p=args.prompt_attn_drop_p,
            train_windows=args.train_windows,
        ).to(device)
    else:
        model = TGLTransformerV2(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            max_seq_len=args.max_seq_len,
            K=args.K,
            planner_layers=args.planner_layers,
            dropout=args.dropout
        ).to(device)
        
    # Parameter count printing
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable_params != total_params:
        print(f"Initialized {args.model_type.upper()} model with {total_params:,} total parameters ({trainable_params:,} active/trainable parameters).")
    else:
        print(f"Initialized {args.model_type.upper()} model with {total_params:,} parameters.")
    
    # 1. Weight Decay Exclusion (exclude biases and LayerNorm parameters from decay)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and (p.dim() >= 2)]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and (p.dim() < 2)]
    optim_groups = [
        {'params': decay_params, 'weight_decay': 0.01},
        {'params': nodecay_params, 'weight_decay': 0.0}
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=args.lr)
    
    # Dynamic Precision Setup
    precision_mode = args.precision
    if precision_mode == 'bf16' and device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        print("Warning: bfloat16 is not supported on this GPU. Falling back to fp16.")
        precision_mode = 'fp16'
        
    if precision_mode == 'fp16' and device.type == 'cuda':
        scaler = GradScaler('cuda')
    else:
        scaler = None
        
    print(f"Using mixed precision mode: {precision_mode.upper()} (GradScaler is {'ENABLED' if scaler is not None else 'DISABLED'})")
    
    # Load checkpoints (with automatic restore from Google Drive sync folder if present)
    checkpoint_dir = os.path.join(args.checkpoint_dir, args.dataset)
    os.makedirs(checkpoint_dir, exist_ok=True)
    metrics_file = f"metrics_{args.dataset}.json" if args.metrics_file == 'metrics.json' else args.metrics_file
    if os.path.dirname(metrics_file):
        os.makedirs(os.path.dirname(metrics_file), exist_ok=True)

    start_epoch, last_completed_step, best_val_perp, checkpoint = 1, None, float('inf'), None
    if not args.restart_fresh:
        restore_from_drive(checkpoint_dir, args.drive_sync_dir, args.model_type, metrics_file)
        start_epoch, last_completed_step, best_val_perp, checkpoint = load_checkpoint(
            model, optimizer, scaler, args.model_type, checkpoint_dir
        )
        
        # [CRITICAL FIX] Force the optimizer to use the new command-line LR instead of the checkpoint's LR
        for param_group in optimizer.param_groups:
            param_group['lr'] = args.lr
            param_group['initial_lr'] = args.lr
        
    if args.resume_step is not None:
        next_step = args.resume_step
        # If we manually set resume_step, we want to stay on the epoch loaded from the checkpoint
        try:
            latest_path = os.path.join(checkpoint_dir, f"latest_checkpoint_{args.model_type}.pt")
            if os.path.exists(latest_path):
                cp = torch.load(latest_path, map_location='cpu')
                start_epoch = cp['epoch']
        except Exception:
            pass
        print(f"Manually overridden resumption step to: {next_step} (Epoch {start_epoch})")
    else:
        next_step = (last_completed_step + 1) if last_completed_step is not None else 0
        
    # Check if we can restore metrics history from the loaded checkpoint
    checkpoint_to_pass = None
    if checkpoint is not None:
        checkpoint_step = checkpoint.get('step', -1)
        if checkpoint_step != -1 and next_step == checkpoint_step + 1:
            checkpoint_to_pass = checkpoint
            print("  [Metrics] Matched checkpoint step. Will resume metrics and losses from checkpoint.")
        else:
            if checkpoint_step != -1:
                print(f"  [Metrics] Warning: Checkpoint step ({checkpoint_step}) does not match next_step - 1 ({next_step - 1}). Starting metrics from scratch.")
            
    # Now build the dataloaders using the loaded checkpoint resumption state
    pin_memory = not args.no_pin_memory and device.type == 'cuda'
    
    # Use ResumableRandomSampler to instantly fast-forward training batches
    train_sampler = ResumableRandomSampler(
        train_dataset, 
        start_step=next_step, 
        batch_size=args.batch_size, 
        drop_last=True
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=(args.num_workers > 0)
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=(args.num_workers > 0)
    )
        
    # Compile the model if enabled (only for single device as torch.compile is incompatible with legacy DataParallel)
    if args.compile:
        if args.model_type == 'tgl':
            print("[Info] Skipping compilation for TGL model to match original eager execution mode.")
        elif torch.cuda.device_count() > 1:
            print("\n[Warning] torch.compile() is not compatible with multi-GPU nn.DataParallel.")
            print("To use model compilation, please restrict training to a single GPU (e.g. set CUDA_VISIBLE_DEVICES=0).")
            print("Skipping compilation to avoid AttributeErrors and replica replication crashes.\n")
        elif hasattr(torch, 'compile'):
            print("Compiling model via torch.compile()... (This may take a moment on the first step)")
            model = torch.compile(model)
        else:
            print("Warning: torch.compile() is not supported on this PyTorch version. Skipping compilation.")
            
    # Wrap model in DataParallel AFTER loading checkpoint and compilation
    if torch.cuda.device_count() > 1:
        print(f"\n[Parallel] Utilizing {torch.cuda.device_count()} GPUs for training!\n")
        model = nn.DataParallel(model)
        
    # 2. Cosine Learning Rate Scheduler with Linear Warmup (10% warmup steps, cosine decay to 10% of max LR)
    steps_per_epoch = math.ceil(len(train_loader) / args.accumulate_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * 0.1)
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Catch up the scheduler to the correct step if resuming training
    steps_taken = (start_epoch - 1) * steps_per_epoch
    if next_step > 0:
        steps_taken += next_step // args.accumulate_steps
    steps_taken = min(steps_taken, total_steps)
    
    if steps_taken > 0:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(steps_taken):
                scheduler.step()
        
    # Read existing metrics file if available to preserve baseline/TGL cross-model comparisons
    metrics_history = []
    if os.path.exists(metrics_file):
        try:
            with open(metrics_file, 'r') as f:
                metrics_history = json.load(f)
            
            if args.restart_fresh:
                # Remove only the current model type metrics
                metrics_history = [m for m in metrics_history if m['model_type'] != args.model_type]
            else:
                # Keep other model types, and current model type up to start_epoch-1
                metrics_history = [m for m in metrics_history if m['model_type'] != args.model_type or m['epoch'] < start_epoch]
        except Exception as e:
            print(f"Warning: Failed to load existing metrics file ({e}). Starting fresh log.")
            
    print(f"Beginning training for model: {args.model_type.upper()} on dataset: {args.dataset.upper()}")
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        epoch_start_time = time.time()
        
        # Reset sampler start step for subsequent epochs
        if epoch > start_epoch and hasattr(train_loader.sampler, 'start_step'):
            train_loader.sampler.start_step = 0
        
        train_results = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, 
            args.model_type, args.prompt_len, args.accumulate_steps,
            save_every_steps=args.save_every_steps,
            save_every_minutes=args.save_every_minutes,
            keep_last_checkpoints=args.keep_last_checkpoints,
            drive_sync_dir=args.drive_sync_dir,
            metrics_every_steps=args.metrics_every_steps,
            checkpoint_dir=checkpoint_dir,
            epoch=epoch,
            best_val_perp=best_val_perp,
            precision_mode=precision_mode,
            next_step=next_step if epoch == start_epoch else 0,
            checkpoint=checkpoint_to_pass if epoch == start_epoch else None,
            metrics_history=metrics_history,
            metrics_file=metrics_file,
            lambda_fore=args.lambda_fore,
            lambda_bound=args.lambda_bound,
            min_prompt_len=args.min_prompt_len,
            max_prompt_len=args.max_prompt_len,
            max_steps_this_epoch=args.max_steps_per_epoch,
        )
        
        val_results = evaluate_model(
            model, val_loader, device, args.model_type, args.prompt_len
        )
        
        epoch_time = time.time() - epoch_start_time
        print(f"Epoch {epoch} finished in {epoch_time:.2f}s | "
              f"Train Loss: {train_results['loss']:.4f} | "
              f"Val Loss (Text): {val_results['text_loss']:.4f} | "
              f"Val Perplexity: {val_results['perplexity']:.4f}")
        
        # Checkpoint checks
        is_best = val_results['perplexity'] < best_val_perp
        if is_best:
            best_val_perp = val_results['perplexity']
            
        save_checkpoint(
            model, optimizer, scaler, epoch, best_val_perp, 
            args.model_type, checkpoint_dir, is_best=is_best,
            drive_sync_dir=args.drive_sync_dir,
        )
        
        # Log metrics for the epoch
        epoch_log = {
            'epoch': epoch,
            'model_type': args.model_type,
            'train_loss': train_results['loss'],
            'train_text_loss': train_results['text_loss'],
            'train_forecasting_loss': train_results['forecasting_loss'],
            'train_boundary_loss': train_results['boundary_loss'],
            'val_loss': val_results['loss'],
            'val_text_loss': val_results['text_loss'],
            'val_perplexity': val_results['perplexity'],
            'epoch_time_sec': epoch_time,
            'step_metrics': train_results['step_metrics']
        }
        
        # Update metrics_history in place to avoid duplicates
        found = False
        for idx, entry in enumerate(metrics_history):
            if entry.get('epoch') == epoch and entry.get('model_type') == args.model_type:
                metrics_history[idx] = epoch_log
                found = True
                break
        if not found:
            metrics_history.append(epoch_log)
        
        # Save metrics to disk atomically to prevent truncation/corruption on interruption
        temp_metrics_file = metrics_file + ".tmp"
        with open(temp_metrics_file, 'w') as f:
            json.dump(metrics_history, f, indent=4)
        os.replace(temp_metrics_file, metrics_file)
        atomic_copy_to_dir(metrics_file, args.drive_sync_dir)
            
    if test_dataset is not None:
        best_ckpt_path = os.path.join(checkpoint_dir, f"best_model_{args.model_type}.pt")
        eval_target = model.module if hasattr(model, 'module') else model
        if hasattr(eval_target, '_orig_mod'):
            eval_target = eval_target._orig_mod
        if os.path.exists(best_ckpt_path):
            ckpt_best = torch.load(best_ckpt_path, map_location=device)
            eval_target.load_state_dict(ckpt_best['model_state_dict'])
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        test_results = evaluate_model(model, test_loader, device, args.model_type, args.prompt_len)
        kv_bytes = eval_target.kv_cache_bytes_per_token(2) if hasattr(eval_target, 'kv_cache_bytes_per_token') else None
        summary_entry = {
            'epoch': 'test',
            'model_type': args.model_type,
            'preset': args.preset,
            'symbiosis_mode': args.symbiosis_mode if args.model_type == 'tgl_modern' else None,
            'prompt_attn_drop_p': args.prompt_attn_drop_p if args.model_type == 'tgl_modern' else None,
            'train_windows': args.train_windows if args.model_type == 'tgl_modern' else None,
            'seed': args.seed,
            'total_params': total_params,
            'active_params': trainable_params,
            'kv_cache_bytes_per_token': kv_bytes,
            'best_val_perplexity': best_val_perp,
            'test_perplexity': test_results['perplexity'],
            'test_full_perplexity': test_results.get('full_perplexity'),
            'test_text_loss': test_results['text_loss'],
            'peak_train_vram_gb': get_gpu_memory(),
        }
        metrics_history.append(summary_entry)
        temp_metrics_file = metrics_file + ".tmp"
        with open(temp_metrics_file, 'w') as f:
            json.dump(metrics_history, f, indent=4)
        os.replace(temp_metrics_file, metrics_file)
        atomic_copy_to_dir(metrics_file, args.drive_sync_dir)
        print(f"Held-out TEST Perplexity ({args.model_type}): {test_results['perplexity']:.4f} | Peak VRAM: {summary_entry['peak_train_vram_gb']:.3f} GB")

    print(f"Training for {args.model_type.upper()} completed successfully!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Baseline, TGL, TGL V2, or Modern Llama/TGL Transformer')
    parser.add_argument('--model_type', type=str, choices=['baseline', 'tgl', 'tgl_v2', 'baseline_modern', 'tgl_modern'], required=True)
    parser.add_argument('--preset', type=str, default=None, choices=list(MODERN_PRESETS.keys()))
    parser.add_argument('--symbiosis_mode', type=str, default='uncond_sg', choices=['uncond_sg', 'cond_sg', 'no_sg', 'ema', 'none'])
    parser.add_argument('--num_kv_heads', type=int, default=None, help='Optional GQA KV head count for modern models')
    parser.add_argument('--min_prompt_len', type=int, default=None, help='Optional random min prompt length per training step')
    parser.add_argument('--max_prompt_len', type=int, default=None, help='Optional random max prompt length per training step')
    parser.add_argument('--eval_test', action='store_true', help='Evaluate best checkpoint on held-out test split at end of training')
    parser.add_argument('--max_steps_per_epoch', type=int, default=None, help='Optional step cap per epoch (useful for smoke tests)')
    parser.add_argument('--dataset', type=str, default='shakespeare')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--accumulate_steps', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--max_seq_len', type=int, default=256)
    parser.add_argument('--prompt_len', type=int, default=64)
    parser.add_argument('--K', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--d_ff', type=int, default=1024)
    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--planner_layers', type=int, default=3, help='Number of layers for the latent planner (TGL V2)')
    parser.add_argument('--restart_fresh', action='store_true')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--save_every_steps', type=int, default=500, help='Save intermediate checkpoints every N steps')
    parser.add_argument('--save_every_minutes', type=float, default=15.0, help='Save intermediate checkpoints every M minutes (0 to disable)')
    parser.add_argument('--keep_last_checkpoints', type=int, default=2, help='Number of historical step checkpoints to retain')
    parser.add_argument('--drive_sync_dir', type=str, default=None, help='Persistent folder (e.g. Google Drive) to atomically mirror checkpoints')
    parser.add_argument('--max_tokens', type=int, default=None, help='Optional token cap for OpenWebText/WikiText training budget')
    parser.add_argument('--metrics_every_steps', type=int, default=1000, help='Log and save step-level metrics to JSON every N steps')
    parser.add_argument('--metrics_file', type=str, default='metrics.json')
    parser.add_argument('--force_char_tokenizer', action='store_true')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of DataLoader worker processes')
    parser.add_argument('--no_pin_memory', action='store_true', help='Disable pin_memory in DataLoader')
    parser.add_argument('--precision', type=str, default='bf16', choices=['fp32', 'fp16', 'bf16'], help='Precision mode')
    parser.add_argument('--compile', action='store_true', help='Enable torch.compile() for accelerated execution')
    parser.add_argument('--resume_step', type=int, default=None, help='Override the starting step when resuming from an older checkpoint')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    
    parser.add_argument('--lambda_fore', type=float, default=0.1, help="Weight for forecasting loss")
    parser.add_argument('--lambda_bound', type=float, default=0.05, help="Weight for boundary loss")
    parser.add_argument('--prompt_attn_drop_p', type=float, default=0.0, help="Upper-layer prompt-attention dropout probability during TGL training")
    parser.add_argument('--train_windows', type=int, default=1, help="Number of planning windows per training sequence in TGLModern")
    args = parser.parse_args()
    main(args)
