import torch
import torch.nn.functional as F
import math
import argparse
from models import BaselineTransformer, TGLTransformer
from dataset import get_dataset_and_tokenizer

@torch.no_grad()
def generate_baseline(model, prompt_tokens, max_new_tokens, temperature=0.8, top_k=40):
    """
    Standard autoregressive generation for baseline model.
    """
    model.eval()
    device = next(model.parameters()).device
    idx = prompt_tokens.clone().to(device)
    
    for _ in range(max_new_tokens):
        # Crop sequence to max length
        idx_cond = idx[:, -model.max_seq_len:]
        logits, _ = model(idx_cond)
        
        # Focus on the last token prediction logits
        logits = logits[:, -1, :] / temperature
        
        # Optional Top-K filter
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
            
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)
        
    return idx

@torch.no_grad()
def generate_tgl(model, prompt_tokens, max_new_tokens, K, temperature=0.8, top_k=40, perturb_mode=None):
    """
    Autoregressive generation for TGL-Transformer using dynamic boundary routing.
    """
    model.eval()
    device = next(model.parameters()).device
    idx = prompt_tokens.clone().to(device)
    
    B, prompt_len = prompt_tokens.shape
    
    # 1. Run the Planner on prompt tokens to get waypoints G: (B, K, d_model)
    prompt_embeds = model.generator.token_embed(idx)
    pos_prompt = torch.arange(0, prompt_len, dtype=torch.long, device=device).unsqueeze(0)
    prompt_embeds = prompt_embeds + model.generator.pos_embed(pos_prompt)
    G = model.planner(prompt_embeds)
    
    # Apply trajectory ablation perturbations (for paper experiments)
    if perturb_mode == 'shuffle':
        # Randomly permute the order of chronological waypoints
        perm = torch.randperm(K, device=device)
        G = G[:, perm, :]
        print(" [Ablation] Waypoint trajectory randomly shuffled.")
    elif perturb_mode == 'noise':
        # Replace the waypoints with random Gaussian noise
        G = torch.randn_like(G) * G.std()
        print(" [Ablation] Waypoint trajectory replaced with random Gaussian noise.")
    
    # 2. Setup tracking for waypoint indices
    # We maintain active waypoint index and boundary accumulator for each sequence in the batch
    active_k = torch.zeros(B, dtype=torch.long, device=device)
    accumulator = torch.zeros(B, device=device)
    
    # We maintain a list of active waypoint indices for the entire generated sequence
    # For prompt tokens, the waypoint is a dummy zero (as defined in training)
    waypoint_history = [None] * prompt_len
    
    for _ in range(max_new_tokens):
        N = idx.size(1)
        # Crop index to fits max sequence length
        if N > model.max_seq_len:
            # Shift historical windows, keeping prompt_len alignment logic
            idx_cond = idx[:, -model.max_seq_len:]
            # Adjust prompt_len contextually if we exceeded the buffer size
            curr_prompt_len = max(0, prompt_len - (N - model.max_seq_len))
        else:
            idx_cond = idx
            curr_prompt_len = prompt_len
            
        # Construct g_seq: (B, N_cond, d_model)
        g_seq = torch.zeros(B, idx_cond.size(1), model.d_model, device=device)
        for t in range(idx_cond.size(1)):
            # Global absolute index of token in full sequence
            abs_t = N - idx_cond.size(1) + t
            
            if abs_t >= prompt_len:
                hist_idx = abs_t - prompt_len
                # Fetch active waypoint for that generation index
                k_at_t = waypoint_history[abs_t]
                if k_at_t is not None:
                    g_seq[:, t, :] = G[torch.arange(B), k_at_t, :]
                    
        # 3. Model forward pass
        logits, boundary_logits, _ = model.generator(idx_cond, g_seq)
        
        # Get predictions for the last token
        last_logits = logits[:, -1, :] / temperature
        last_boundary_logits = boundary_logits[:, -1]
        
        # Predict transition completions
        p_transition = torch.sigmoid(last_boundary_logits) # (B,)
        
        # Update accumulators
        accumulator += p_transition
        
        # Advance waypoint if accumulator crosses 1.0
        for b in range(B):
            if accumulator[b] >= 1.0:
                active_k[b] = min(active_k[b] + 1, K - 1)
                accumulator[b] -= 1.0 # Keep remainder
                
        # Top-K sampling
        if top_k is not None:
            v, _ = torch.topk(last_logits, min(top_k, last_logits.size(-1)))
            last_logits[last_logits < v[:, [-1]]] = -float('Inf')
            
        probs = F.softmax(last_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        # Append token and record the waypoint chosen for the NEXT step
        idx = torch.cat((idx, next_token), dim=1)
        waypoint_history.append(active_k.clone())
        
    return idx

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset & tokenizer to get vocab dimensions
    _, _, tokenizer = get_dataset_and_tokenizer(
        dataset_name=args.dataset, max_seq_len=args.max_seq_len,
        force_char_tokenizer=args.force_char_tokenizer
    )
    
    # Create model structure
    if args.model_type == 'baseline':
        model = BaselineTransformer(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            max_seq_len=args.max_seq_len,
            dropout=0.0
        ).to(device)
        checkpoint_path = f"{args.checkpoint_dir}/best_model_baseline.pt"
    else:
        model = TGLTransformer(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            max_seq_len=args.max_seq_len,
            K=args.K,
            dropout=0.0
        ).to(device)
        checkpoint_path = f"{args.checkpoint_dir}/best_model_tgl.pt"
        
    # Load weights
    print(f"Loading weights from {checkpoint_path}...")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("Weights loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Checkpoint file '{checkpoint_path}' not found. Please train the model first.")
        return
        
    # Standard prompt
    prompt = args.prompt
    print(f"\nPrompt: '{prompt}'")
    
    prompt_tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    
    print("\nGenerating...")
    if args.model_type == 'baseline':
        output_tokens = generate_baseline(
            model, prompt_tokens, max_new_tokens=args.max_new_tokens, 
            temperature=args.temperature, top_k=args.top_k
        )
    else:
        output_tokens = generate_tgl(
            model, prompt_tokens, max_new_tokens=args.max_new_tokens, K=args.K,
            temperature=args.temperature, top_k=args.top_k, perturb_mode=args.perturb_mode
        )
        
    generated_text = tokenizer.decode(output_tokens[0].tolist())
    print("-" * 50)
    print(generated_text)
    print("-" * 50)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="TGL-Transformer Generation and Evaluation Script")
    parser.add_argument('--model_type', type=str, required=True, choices=['baseline', 'tgl'])
    parser.add_argument('--dataset', type=str, default='shakespeare', choices=['shakespeare', 'wikitext2'])
    parser.add_argument('--prompt', type=str, default="ROMEO:\nWhat light through yonder window breaks?")
    parser.add_argument('--max_new_tokens', type=int, default=100)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--top_k', type=int, default=40)
    parser.add_argument('--max_seq_len', type=int, default=256)
    parser.add_argument('--K', type=int, default=8)
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--d_ff', type=int, default=1024)
    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--force_char_tokenizer', action='store_true')
    parser.add_argument('--perturb_mode', type=str, default=None, choices=[None, 'shuffle', 'noise'],
                        help="Trajectory perturbation mode for planning ablation experiments")
    
    args = parser.parse_args()
    main(args)
