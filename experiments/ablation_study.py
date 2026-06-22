import os
import sys
import math
import torch
from torch.utils.data import DataLoader

# Add parent directory to path so we can import from models and dataset
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from models import TGLTransformer, TGLTransformerV2
from dataset import get_dataset_and_tokenizer

@torch.no_grad()
def evaluate_ablation(model, dataloader, device, prompt_len, model_type, ablation_mode=None):
    model.eval()
    total_loss_text = 0.0
    
    print(f"\nRunning evaluation with ablation_mode: {ablation_mode if ablation_mode else 'NORMAL'}")
    
    for step, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)
        
        # Forward pass with ablation mode
        if model_type == 'tgl_v2':
            outputs = model(x, prompt_len, targets=y, ablation_mode=ablation_mode)
        else:
            outputs = model(x, prompt_len, targets=y, ablation_mode=ablation_mode)
            
        loss_text = outputs[3] # loss_text is the 4th return value
        total_loss_text += loss_text.item()
        
        if step % 50 == 0 and step > 0:
            print(f"  [Step {step}/{len(dataloader)}] current avg text loss: {total_loss_text / (step + 1):.4f}")
            
    num_steps = len(dataloader)
    avg_loss_text = total_loss_text / num_steps
    perplexity = math.exp(avg_loss_text) if avg_loss_text < 20 else float('inf')
    
    print(f"-> FINAL PERPLEXITY ({ablation_mode if ablation_mode else 'NORMAL'}): {perplexity:.4f}\n")
    return perplexity

def main():
    parser = argparse.ArgumentParser(description="Zero-Shot Ablation Study")
    parser.add_argument('--model_type', type=str, default='tgl_v2', choices=['tgl', 'tgl_v2'])
    parser.add_argument('--dataset', type=str, default='openwebtext-10')
    parser.add_argument('--ckpt', type=str, required=True, help="Path to checkpoint")
    
    # Model config
    parser.add_argument('--d_model', type=int, default=1024)
    parser.add_argument('--num_heads', type=int, default=16)
    parser.add_argument('--d_ff', type=int, default=4096)
    parser.add_argument('--num_layers', type=int, default=12)
    parser.add_argument('--planner_layers', type=int, default=3)
    parser.add_argument('--max_seq_len', type=int, default=256)
    parser.add_argument('--K', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=16)
    
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    prompt_len = 64
    
    # Load dataset
    _, val_dataset, tokenizer = get_dataset_and_tokenizer(
        dataset_name=args.dataset, max_seq_len=args.max_seq_len
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Instantiate Model
    if args.model_type == 'tgl_v2':
        model = TGLTransformerV2(
            vocab_size=tokenizer.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
            d_ff=args.d_ff, num_layers=args.num_layers, max_seq_len=args.max_seq_len, K=args.K, 
            planner_layers=args.planner_layers, dropout=0.0
        ).to(device)
    else:
        model = TGLTransformer(
            vocab_size=tokenizer.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
            d_ff=args.d_ff, num_layers=args.num_layers, max_seq_len=args.max_seq_len, K=args.K, dropout=0.0
        ).to(device)
    
    print(f"Loading checkpoint from {args.ckpt}...")
    checkpoint = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("Checkpoint loaded successfully.")
    
    # Run ablation experiments
    modes = [None, 'zero', 'random', 'shuffle']
    results = {}
    
    for mode in modes:
        perp = evaluate_ablation(model, val_loader, device, prompt_len, args.model_type, ablation_mode=mode)
        mode_name = mode if mode else 'NORMAL'
        results[mode_name] = perp
        
    print("========================================")
    print(f"       ABLATION STUDY RESULTS ({args.model_type.upper()})")
    print("========================================")
    for mode, perp in results.items():
        print(f"  {mode.upper():<10} : {perp:.4f}")
    print("========================================")

if __name__ == '__main__':
    main()
