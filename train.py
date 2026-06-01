import os
import sys
import time
import json
import math
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast

from models import BaselineTransformer, TGLTransformer
from dataset import get_dataset_and_tokenizer

def get_gpu_memory():
    """Returns current peak GPU memory in GB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024**3)
    return 0.0

def save_checkpoint(model, optimizer, scaler, epoch, best_val_perp, model_type, checkpoint_dir, is_best=False):
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Handle DataParallel wrapped models
    model_state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
    
    state = {
        'epoch': epoch,
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'best_val_perp': best_val_perp
    }
    
    # Save latest
    latest_path = os.path.join(checkpoint_dir, f"latest_checkpoint_{model_type}.pt")
    torch.save(state, latest_path)
    
    # Save best if applicable
    if is_best:
        best_path = os.path.join(checkpoint_dir, f"best_model_{model_type}.pt")
        torch.save(state, best_path)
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
            epoch = checkpoint['epoch'] + 1
            best_val_perp = checkpoint['best_val_perp']
            print(f"Resumed from epoch {epoch} (Previous Best Perplexity: {best_val_perp:.4f})")
            return epoch, best_val_perp
        except Exception as e:
            print(f"\n[Warning] Checkpoint parameter/shape mismatch detected: {e}")
            print("Ignoring incompatible checkpoint and restarting training from scratch.\n")
            return 1, float('inf')
    print("No checkpoint found. Starting from scratch.")
    return 1, float('inf')

def train_one_epoch(model, dataloader, optimizer, scheduler, scaler, device, model_type, prompt_len, accumulate_steps):
    model.train()
    total_loss = 0.0
    total_loss_text = 0.0
    total_loss_fore = 0.0
    total_loss_bound = 0.0
    
    start_time = time.time()
    optimizer.zero_grad(set_to_none=True)
    
    step_metrics = []
    
    for step, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)
        
        # Determine training forward logic
        with autocast(device_type='cuda' if 'cuda' in device.type else 'cpu', dtype=torch.float16):
            if model_type == 'baseline':
                logits, loss = model(x, targets=y)
                loss = loss.mean()
                loss_text = loss
                loss_fore = torch.tensor(0.0, device=device)
                loss_bound = torch.tensor(0.0, device=device)
            else: # tgl
                logits, G, boundary_logits, loss_text, loss_fore, loss_bound = model(x, prompt_len, targets=y)
                loss_text = loss_text.mean()
                loss_fore = loss_fore.mean()
                loss_bound = loss_bound.mean()
                # Combine losses
                loss = loss_text + args.lambda_fore * loss_fore + args.lambda_bound * loss_bound
            
            # Scale loss for gradient accumulation
            loss = loss / accumulate_steps
            
        # Backward pass with scaled gradients
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
            
        # Accumulate metrics
        total_loss += loss.item() * accumulate_steps
        total_loss_text += loss_text.item()
        total_loss_fore += loss_fore.item()
        total_loss_bound += loss_bound.item()
        
        # Step optimizer after accumulation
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
            scheduler.step() # Step learning rate decay per optimizer step
            if model_type == 'tgl':
                actual_model = model.module if hasattr(model, 'module') else model
                actual_model.update_ema() # Stable target network update
                
        # Logging every 10 steps
        if step % 10 == 0:
            current_loss = total_loss / (step + 1)
            text_l = total_loss_text / (step + 1)
            fore_l = total_loss_fore / (step + 1)
            bound_l = total_loss_bound / (step + 1)
            
            gpu_mem = get_gpu_memory()
            elapsed = time.time() - start_time
            steps_per_sec = (step + 1) / elapsed
            
            print(f"  [Step {step:4d}/{len(dataloader)}] Loss: {current_loss:.4f} | "
                  f"Text: {text_l:.4f} | Fore: {fore_l:.4f} | Bound: {bound_l:.4f} | "
                  f"Speed: {steps_per_sec:.2f} steps/s | VRAM: {gpu_mem:.2f} GB")
            
            step_metrics.append({
                'step': step,
                'loss': current_loss,
                'text_loss': text_l,
                'forecasting_loss': fore_l,
                'boundary_loss': bound_l,
                'vram_gb': gpu_mem
            })
            
    num_steps = len(dataloader)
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
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        if model_type == 'baseline':
            _, loss = model(x, targets=y)
            loss_text = loss.mean()
        else: # tgl
            _, _, _, loss_text, _, _ = model(x, prompt_len, targets=y)
            loss_text = loss_text.mean()
            
        loss = loss_text
            
        total_loss += loss.item()
        total_loss_text += loss_text.item()
        
    num_steps = len(dataloader)
    avg_loss_text = total_loss_text / num_steps
    perplexity = math.exp(avg_loss_text) if avg_loss_text < 20 else float('inf')
    
    return {
        'loss': total_loss / num_steps,
        'text_loss': avg_loss_text,
        'perplexity': perplexity
    }

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    
    # Load dataset
    train_dataset, val_dataset, tokenizer = get_dataset_and_tokenizer(
        dataset_name=args.dataset, max_seq_len=args.max_seq_len,
        force_char_tokenizer=args.force_char_tokenizer
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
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
    else:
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
        
    # Parameter count printing
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized {args.model_type.upper()} model with {total_params:,} parameters.")
    
    # 1. Weight Decay Exclusion (exclude biases and LayerNorm parameters from decay)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and (p.dim() >= 2)]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and (p.dim() < 2)]
    optim_groups = [
        {'params': decay_params, 'weight_decay': 0.01},
        {'params': nodecay_params, 'weight_decay': 0.0}
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=args.lr)
    
    # FP16 Grad Scaler
    scaler = GradScaler('cuda') if device.type == 'cuda' else None
    
    # Load checkpoints
    checkpoint_dir = os.path.join(args.checkpoint_dir, args.dataset)
    metrics_file = f"metrics_{args.dataset}.json" if args.metrics_file == 'metrics.json' else args.metrics_file

    start_epoch, best_val_perp = 1, float('inf')
    if not args.restart_fresh:
        start_epoch, best_val_perp = load_checkpoint(
            model, optimizer, scaler, args.model_type, checkpoint_dir
        )
        
    # Wrap model in DataParallel AFTER loading checkpoint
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
    if start_epoch > 1:
        steps_taken = (start_epoch - 1) * steps_per_epoch
        steps_taken = min(steps_taken, total_steps)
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
        
        train_results = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, 
            args.model_type, args.prompt_len, args.accumulate_steps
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
            args.model_type, checkpoint_dir, is_best=is_best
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
        metrics_history.append(epoch_log)
        
        # Save metrics to disk
        with open(metrics_file, 'w') as f:
            json.dump(metrics_history, f, indent=4)
            
    print(f"Training for {args.model_type.upper()} completed successfully!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="TGL-Transformer Training Pipeline")
    parser.add_argument('--model_type', type=str, required=True, choices=['baseline', 'tgl'])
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
    parser.add_argument('--restart_fresh', action='store_true')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--metrics_file', type=str, default='metrics.json')
    parser.add_argument('--force_char_tokenizer', action='store_true')
    
    parser.add_argument('--lambda_fore', type=float, default=0.1, help="Weight for forecasting loss")
    parser.add_argument('--lambda_bound', type=float, default=0.05, help="Weight for boundary loss")
    args = parser.parse_args()
    main(args)
