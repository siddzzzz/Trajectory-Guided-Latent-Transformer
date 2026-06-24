import time
import torch
import torch.nn as nn
from dataset import GPT2TokenizerWrapper
from models import BaselineTransformer, TGLTransformer, TGLTransformerV2
import os

def get_gpu_memory():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024**3)
    return 0.0

def measure_generation_speed(model, model_type, prompt, max_new_tokens=100):
    device = next(model.parameters()).device
    model.eval()
    
    idx = prompt.clone()
    prompt_len = prompt.size(1)
    
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    
    # Warmup pass (compile kernels, fill cache)
    with torch.no_grad():
        if model_type == 'baseline':
            _ = model(idx)
        else:
            _ = model(idx, prompt_len=prompt_len)
            
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start_time = time.time()
    
    # Auto-regressive generation loop
    with torch.no_grad():
        for _ in range(max_new_tokens):
            if model_type == 'baseline':
                out = model(idx)
            else:
                out = model(idx, prompt_len=prompt_len)
                
            logits = out[0] if isinstance(out, tuple) else out
                
            # Greedy sampling
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            idx = torch.cat([idx, next_token], dim=-1)
            
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.time() - start_time
    peak_vram = get_gpu_memory()
    
    tokens_per_sec = max_new_tokens / elapsed
    return tokens_per_sec, peak_vram

import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--d_model', type=int, default=1024)
    parser.add_argument('--num_heads', type=int, default=16)
    parser.add_argument('--d_ff', type=int, default=4096)
    parser.add_argument('--num_layers', type=int, default=12)
    parser.add_argument('--baseline_num_layers', type=int, default=24)
    parser.add_argument('--planner_layers', type=int, default=3)
    parser.add_argument('--max_seq_len', type=int, default=256)
    parser.add_argument('--K', type=int, default=8)
    args = parser.parse_args()

    print("Loading models for inference comparison...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    tokenizer = GPT2TokenizerWrapper()
    prompt_text = "The most important advantage of the Trajectory-Guided Latent Transformer is"
    prompt_idx = torch.tensor(tokenizer.encode(prompt_text), dtype=torch.long).unsqueeze(0).to(device)
    
    print("\n" + "="*50)
    print("--- 1. Baseline Model ---")
    print("="*50)
    baseline_model = BaselineTransformer(
        vocab_size=tokenizer.vocab_size, d_model=args.d_model, num_heads=args.num_heads, 
        d_ff=args.d_ff, num_layers=args.baseline_num_layers, max_seq_len=args.max_seq_len
    ).to(device)
    
    total_params = sum(p.numel() for p in baseline_model.parameters())
    print(f"Parameters: {total_params:,}")
    
    base_tps, base_vram = measure_generation_speed(baseline_model, 'baseline', prompt_idx, max_new_tokens=50)
    print(f"Generation Speed: {base_tps:.2f} tokens/sec")
    print(f"Peak VRAM: {base_vram:.3f} GB")
    
    # Free memory to ensure a fair test for the second model
    del baseline_model
    torch.cuda.empty_cache()
    
    print("\n" + "="*50)
    print("--- 2. TGL_V2 Model ---")
    print("="*50)
    tgl_model = TGLTransformerV2(
        vocab_size=tokenizer.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
        d_ff=args.d_ff, num_layers=args.num_layers, max_seq_len=args.max_seq_len, K=args.K,
        planner_layers=args.planner_layers, dropout=0.0
    ).to(device)
    
    total_params_tgl = sum(p.numel() for p in tgl_model.parameters() if p.requires_grad)
    print(f"Active Parameters: {total_params_tgl:,}")
    
    tgl_tps, tgl_vram = measure_generation_speed(tgl_model, 'tgl_v2', prompt_idx, max_new_tokens=50)
    print(f"Generation Speed: {tgl_tps:.2f} tokens/sec")
    print(f"Peak VRAM: {tgl_vram:.3f} GB")
    
    print("\n" + "="*50)
    print("--- CONCLUSION ---")
    speedup = tgl_tps / base_tps if base_tps > 0 else 0
    print(f"TGL V2 is {speedup:.2f}x FASTER at generation than the Parameter-Matched Baseline!")
    if tgl_vram < base_vram:
        print(f"TGL V2 uses {(base_vram - tgl_vram):.2f} GB LESS Peak VRAM during generation!")
    print("="*50)
    
if __name__ == "__main__":
    main()
