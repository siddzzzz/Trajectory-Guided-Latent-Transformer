import os
import sys
import math
import torch
from torch.utils.data import DataLoader

# Add parent directory to path so we can import from models and dataset
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import TGLTransformer
from dataset import get_dataset_and_tokenizer

@torch.no_grad()
def evaluate_ablation(model, dataloader, device, prompt_len, ablation_mode=None):
    model.eval()
    total_loss_text = 0.0
    
    print(f"\nRunning evaluation with ablation_mode: {ablation_mode if ablation_mode else 'NORMAL'}")
    
    for step, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)
        
        # Forward pass with ablation mode
        _, _, _, loss_text, _, _ = model(x, prompt_len, targets=y, ablation_mode=ablation_mode)
        total_loss_text += loss_text.item()
        
        if step % 50 == 0 and step > 0:
            print(f"  [Step {step}/{len(dataloader)}] current avg text loss: {total_loss_text / (step + 1):.4f}")
            
    num_steps = len(dataloader)
    avg_loss_text = total_loss_text / num_steps
    perplexity = math.exp(avg_loss_text) if avg_loss_text < 20 else float('inf')
    
    print(f"-> FINAL PERPLEXITY ({ablation_mode if ablation_mode else 'NORMAL'}): {perplexity:.4f}\n")
    return perplexity

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    dataset_name = "wikitext2"
    prompt_len = 64
    max_seq_len = 256
    batch_size = 8  # Larger batch size for faster evaluation
    
    # Load dataset
    _, val_dataset, tokenizer = get_dataset_and_tokenizer(
        dataset_name=dataset_name, max_seq_len=max_seq_len
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Instantiate Model
    model = TGLTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=256,
        num_heads=8,
        d_ff=1024,
        num_layers=6,
        max_seq_len=max_seq_len,
        K=8,
        dropout=0.1
    ).to(device)
    
    # Load best checkpoint
    checkpoint_path = os.path.join("checkpoints", dataset_name, "best_model_tgl.pt")
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return
        
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("Checkpoint loaded successfully.")
    
    # Run ablation experiments
    modes = [None, 'zero', 'random', 'shuffle']
    results = {}
    
    for mode in modes:
        perp = evaluate_ablation(model, val_loader, device, prompt_len, ablation_mode=mode)
        mode_name = mode if mode else 'NORMAL'
        results[mode_name] = perp
        
    print("========================================")
    print("       ABLATION STUDY RESULTS           ")
    print("========================================")
    for mode, perp in results.items():
        print(f"  {mode.upper():<10} : {perp:.4f}")
    print("========================================")

if __name__ == '__main__':
    main()
