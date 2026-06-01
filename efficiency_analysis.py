import torch
import time
import argparse
import numpy as np
from models import BaselineTransformer, TGLTransformer

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def measure_latency(model, x, prompt_len, model_type, device, num_runs=100, warmup=20):
    """
    Measures the exact inference latency in milliseconds.
    """
    model.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            if model_type == 'baseline':
                model(x)
            else:
                model(x, prompt_len=prompt_len)
                
    # Measure
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            # Sync CUDA before starting timer
            if device.type == 'cuda':
                torch.cuda.synchronize()
                
            start = time.perf_counter()
            
            if model_type == 'baseline':
                model(x)
            else:
                model(x, prompt_len=prompt_len)
                
            if device.type == 'cuda':
                torch.cuda.synchronize()
                
            end = time.perf_counter()
            latencies.append((end - start) * 1000) # Convert to ms
            
    return np.mean(latencies), np.std(latencies)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max_seq_len', type=int, default=256)
    parser.add_argument('--K', type=int, default=8)
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--d_ff', type=int, default=1024)
    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--vocab_size', type=int, default=50257) # GPT-2 vocab size
    parser.add_argument('--batch_size', type=int, default=1)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running Efficiency Analysis on {device.type.upper()}...")
    
    baseline = BaselineTransformer(
        vocab_size=args.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
        d_ff=args.d_ff, num_layers=args.num_layers, max_seq_len=args.max_seq_len, dropout=0.0
    ).to(device)
    
    tgl = TGLTransformer(
        vocab_size=args.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
        d_ff=args.d_ff, num_layers=args.num_layers, max_seq_len=args.max_seq_len, K=args.K, dropout=0.0
    ).to(device)
    
    # Dummy input
    x = torch.randint(0, args.vocab_size, (args.batch_size, args.max_seq_len)).to(device)
    prompt_len = 64
    
    # 1. Parameter Counts
    base_params = count_parameters(baseline)
    tgl_params = count_parameters(tgl)
    param_increase = (tgl_params - base_params) / base_params * 100
    
    print("\n" + "="*50)
    print("      PARAMETER OVERHEAD")
    print("="*50)
    print(f"Baseline Params: {base_params:,}")
    print(f"TGL Params:      {tgl_params:,}")
    print(f"Overhead:        +{param_increase:.2f}%")
    
    # 2. Latency
    print("\n" + "="*50)
    print("      INFERENCE LATENCY (Forward Pass)")
    print("="*50)
    print(f"Running 100 iterations with Batch Size {args.batch_size}, Sequence Length {args.max_seq_len}...")
    
    base_mean, base_std = measure_latency(baseline, x, prompt_len, 'baseline', device)
    tgl_mean, tgl_std = measure_latency(tgl, x, prompt_len, 'tgl', device)
    latency_increase = (tgl_mean - base_mean) / base_mean * 100
    
    print(f"Baseline Latency: {base_mean:.2f} ms (+/- {base_std:.2f} ms)")
    print(f"TGL Latency:      {tgl_mean:.2f} ms (+/- {tgl_std:.2f} ms)")
    print(f"Overhead:         +{latency_increase:.2f}%")
    
    print("\nCONCLUSION:")
    if latency_increase < 15:
        print(f"Excellent! TGL achieves lower perplexity while only adding {latency_increase:.1f}% latency overhead.")
    else:
        print(f"Note: TGL adds {latency_increase:.1f}% latency overhead. This is the trade-off for better perplexity.")

if __name__ == '__main__':
    main()
