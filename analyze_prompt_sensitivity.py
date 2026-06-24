import argparse
import torch
import matplotlib.pyplot as plt
import os
import json
import numpy as np
from models import TGLTransformerV2, BaselineTransformer
from dataset import get_dataset_and_tokenizer
from torch.utils.data import DataLoader
from tqdm import tqdm

@torch.no_grad()
def evaluate_prompt_lengths(model, val_loader, prompt_lengths, device):
    model.eval()
    results = []
    
    for p_len in prompt_lengths:
        total_loss = 0.0
        batches = 0
        
        print(f"Evaluating with prompt length: {p_len} tokens...")
        for x, y in tqdm(val_loader, desc=f"P={p_len}", leave=False):
            x, y = x.to(device), y.to(device)
            
            if hasattr(model, 'planner'):
                # TGL_V2
                logits, _, _, loss_text, _, _ = model(x, prompt_len=p_len, targets=y)
            else:
                # Baseline ignores prompt_len for the forward pass, but we only calculate loss on targets
                # We need to construct identical targets where the prompt is ignored (-1.0)
                y_baseline = y.clone()
                y_baseline[:, :p_len] = -1.0 # Ignore prompt
                logits, loss_text = model(x, targets=y_baseline)
                
            total_loss += loss_text.item()
            batches += 1
            
            # Stop early for speed (e.g. 50 batches is enough for a smooth curve)
            if batches >= 50:
                break
                
        avg_loss = total_loss / batches
        perplexity = np.exp(avg_loss)
        results.append(perplexity)
        print(f"  -> Perplexity: {perplexity:.4f}")
        
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tgl_ckpt', type=str, required=True)
    parser.add_argument('--baseline_ckpt', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='openwebtext-10')
    parser.add_argument('--d_model', type=int, default=1024)
    parser.add_argument('--num_heads', type=int, default=16)
    parser.add_argument('--d_ff', type=int, default=4096)
    parser.add_argument('--num_layers', type=int, default=12)
    parser.add_argument('--baseline_num_layers', type=int, default=24)
    parser.add_argument('--planner_layers', type=int, default=3)
    parser.add_argument('--K', type=int, default=8)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Loading Dataset and Model...")
    
    val_dataset, _, tokenizer = get_dataset_and_tokenizer(dataset_name=args.dataset, max_seq_len=256)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    # Load TGL V2
    print("Evaluating TGL_V2...")
    model_tgl = TGLTransformerV2(
        vocab_size=tokenizer.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
        d_ff=args.d_ff, num_layers=args.num_layers, max_seq_len=256, K=args.K, 
        planner_layers=args.planner_layers, dropout=0.0
    ).to(device)
    model_tgl.load_state_dict(torch.load(args.tgl_ckpt, map_location=device)['model_state_dict'])
    
    prompt_lengths = [4, 8, 16, 32, 64, 128]
    tgl_perplexities = evaluate_prompt_lengths(model_tgl, val_loader, prompt_lengths, device)
    
    # Free memory
    del model_tgl
    torch.cuda.empty_cache()
    
    # Load Baseline
    print("Evaluating BASELINE...")
    model_baseline = BaselineTransformer(
        vocab_size=tokenizer.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
        d_ff=args.d_ff, num_layers=args.baseline_num_layers, max_seq_len=256, dropout=0.0
    ).to(device)
    model_baseline.load_state_dict(torch.load(args.baseline_ckpt, map_location=device)['model_state_dict'])
    
    baseline_perplexities = evaluate_prompt_lengths(model_baseline, val_loader, prompt_lengths, device)
    
    plt.figure(figsize=(10, 6))
    plt.plot(prompt_lengths, tgl_perplexities, marker='o', linewidth=2, color='darkorchid', label="TGL_V2 (12-layer)")
    plt.plot(prompt_lengths, baseline_perplexities, marker='s', linewidth=2, color='slategray', label="Baseline (24-layer)")
    
    plt.title("Prompt Context Sensitivity (Zero-Shot Trajectory Generation)")
    plt.xlabel("Prompt Length (Number of Tokens)")
    plt.ylabel("Validation Perplexity (Lower is Better)")
    plt.grid(True, alpha=0.3)
    
    # Annotate points
    for x, y_tgl, y_base in zip(prompt_lengths, tgl_perplexities, baseline_perplexities):
        plt.annotate(f"{y_tgl:.1f}", (x, y_tgl), textcoords="offset points", xytext=(0,10), ha='center', color='darkorchid')
        plt.annotate(f"{y_base:.1f}", (x, y_base), textcoords="offset points", xytext=(0,-15), ha='center', color='slategray')
    
    plt.legend()
    os.makedirs("plots", exist_ok=True)
    plt.tight_layout()
    plt.savefig("plots/prompt_sensitivity.png", dpi=300)
    print("Saved Prompt Sensitivity graph to plots/prompt_sensitivity.png")
    
    # Save raw data for replotting
    raw_data = {
        "prompt_lengths": prompt_lengths,
        "tgl_perplexities": tgl_perplexities,
        "baseline_perplexities": baseline_perplexities
    }
    with open("plots/prompt_sensitivity_data.json", "w") as f:
        json.dump(raw_data, f, indent=4)
    print("Saved raw data to plots/prompt_sensitivity_data.json")

if __name__ == "__main__":
    main()
