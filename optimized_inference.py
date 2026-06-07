import time
import torch
import math
import torch.nn as nn
from dataset import GPT2TokenizerWrapper
from models import BaselineTransformer, TGLTransformer
import os

def get_gpu_memory():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024**3)
    return 0.0

def measure_generation_speed_baseline(model, prompt, max_new_tokens=50):
    device = next(model.parameters()).device
    model.eval()
    idx = prompt.clone()
    
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        
    with torch.no_grad():
        _ = model(idx)
        
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(idx)
            logits = out[0] if isinstance(out, tuple) else out
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            idx = torch.cat([idx, next_token], dim=-1)
            
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.time() - start_time
    peak_vram = get_gpu_memory()
    
    return max_new_tokens / elapsed, peak_vram

def measure_generation_speed_tgl_optimized(model, prompt, max_new_tokens=50):
    device = next(model.parameters()).device
    model.eval()
    
    B, prompt_len = prompt.size()
    K = model.K
    d_model = model.d_model
    
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        
    with torch.no_grad():
        _ = model(prompt, prompt_len=prompt_len)
        
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start_time = time.time()
    
    # --- OPTIMIZED INFERENCE ---
    with torch.no_grad():
        # 1. Run the Planner exactly ONCE
        prompt_embeds = model.generator.token_embed(prompt)
        pos_prompt = torch.arange(0, prompt_len, dtype=torch.long, device=device).unsqueeze(0)
        prompt_embeds = prompt_embeds + model.generator.pos_embed(pos_prompt)
        G = model.planner(prompt_embeds) # (B, K, d_model)
        
        # 2. Vectorized construction of g_seq for all future tokens
        N_total = prompt_len + max_new_tokens
        g_seq_full = torch.zeros(B, N_total, d_model, device=device)
        
        L_r = max_new_tokens
        C = math.ceil(L_r / K)
        
        # Vectorized interpolation (No Python for loops)
        t_resp = torch.arange(L_r, device=device) # (L_r,)
        k = torch.clamp(t_resp // C, max=K - 1) # (L_r,)
        alpha = ((t_resp - k * C) / C).unsqueeze(-1).unsqueeze(0).expand(B, L_r, d_model) # (B, L_r, d_model)
        
        mask_0 = (k == 0).float().unsqueeze(-1).unsqueeze(0).expand(B, L_r, d_model)
        
        k_expand = k.unsqueeze(-1).unsqueeze(0).expand(B, L_r, d_model)
        k_minus_1 = torch.clamp(k - 1, min=0).unsqueeze(-1).unsqueeze(0).expand(B, L_r, d_model)
        
        G_k = torch.gather(G, 1, k_expand)
        G_k_minus_1 = torch.gather(G, 1, k_minus_1)
        
        g_seq_future = mask_0 * G_k + (1 - mask_0) * ((1.0 - alpha) * G_k_minus_1 + alpha * G_k)
        
        # Slot it into the full g_seq (prompt part remains zeros)
        g_seq_full[:, prompt_len:, :] = g_seq_future
        
        # 3. Generation Loop
        idx = prompt.clone()
        for step in range(max_new_tokens):
            curr_len = prompt_len + step
            
            # Pass only through the generator, slicing the pre-built g_seq up to current length
            out = model.generator(idx, g_seq_full[:, :curr_len, :])
            logits = out[0]
            
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            idx = torch.cat([idx, next_token], dim=-1)
            
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.time() - start_time
    peak_vram = get_gpu_memory()
    
    return max_new_tokens / elapsed, peak_vram

def main():
    print("Loading models for OPTIMIZED inference comparison...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    tokenizer = GPT2TokenizerWrapper()
    prompt_text = "The most important advantage of the Trajectory-Guided Latent Transformer is"
    prompt_idx = torch.tensor(tokenizer.encode(prompt_text), dtype=torch.long).unsqueeze(0).to(device)
    
    print("\n" + "="*50)
    print("--- 1. Baseline Model (Matched Parameters: 82.5M) ---")
    print("="*50)
    baseline_model = BaselineTransformer(
        vocab_size=tokenizer.vocab_size, d_model=512, num_heads=8, d_ff=2048, num_layers=18, max_seq_len=256
    ).to(device)
    
    checkpoint_path = "kaggle_run/baseline 82 million parameter/best_model_baseline.pt"
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        baseline_model.load_state_dict(torch.load(checkpoint_path, map_location=device)['model_state_dict'], strict=False)
        
    base_tps, base_vram = measure_generation_speed_baseline(baseline_model, prompt_idx, max_new_tokens=50)
    print(f"Generation Speed: {base_tps:.2f} tokens/sec")
    print(f"Peak VRAM: {base_vram:.3f} GB")
    
    del baseline_model
    torch.cuda.empty_cache()
    
    print("\n" + "="*50)
    print("--- 2. TGL Model (OPTIMIZED Inference) ---")
    print("="*50)
    tgl_model = TGLTransformer(
        vocab_size=tokenizer.vocab_size, d_model=512, num_heads=8, d_ff=2048, num_layers=8, max_seq_len=256, K=8
    ).to(device)
    
    checkpoint_path = "kaggle_run/tgl_k8/best_model_tgl.pt"
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        tgl_model.load_state_dict(torch.load(checkpoint_path, map_location=device)['model_state_dict'], strict=False)
        
    tgl_tps, tgl_vram = measure_generation_speed_tgl_optimized(tgl_model, prompt_idx, max_new_tokens=50)
    print(f"Generation Speed: {tgl_tps:.2f} tokens/sec")
    print(f"Peak VRAM: {tgl_vram:.3f} GB")
    
    print("\n" + "="*50)
    print("--- OPTIMIZED CONCLUSION ---")
    speedup = tgl_tps / base_tps if base_tps > 0 else 0
    print(f"TGL is {speedup:.2f}x FASTER at generation than the Parameter-Matched Baseline!")
    if tgl_vram < base_vram:
        print(f"TGL uses {(base_vram - tgl_vram):.3f} GB LESS Peak VRAM during generation!")
    print("="*50)
    
if __name__ == "__main__":
    main()
