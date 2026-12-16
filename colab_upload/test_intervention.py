import os
import argparse
import torch
import torch.nn.functional as F
from models import TGLTransformerV2
from dataset import get_dataset_and_tokenizer

@torch.no_grad()
def generate_tgl_custom(model, prompt_tokens, max_new_tokens, K, custom_G, temperature=0.8, top_k=40, seed=42):
    model.eval()
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    idx = prompt_tokens.clone().to(device)
    
    B, prompt_len = prompt_tokens.shape
    active_k = torch.zeros(B, dtype=torch.long, device=device)
    accumulator = torch.zeros(B, device=device)
    waypoint_history = [None] * prompt_len
    
    for step in range(max_new_tokens):
        N = idx.size(1)
        if N > model.max_seq_len:
            idx_cond = idx[:, -model.max_seq_len:]
        else:
            idx_cond = idx
            
        g_seq = torch.zeros(B, idx_cond.size(1), model.d_model, device=device)
        for t in range(idx_cond.size(1)):
            abs_t = N - idx_cond.size(1) + t
            if abs_t >= prompt_len:
                k_at_t = waypoint_history[abs_t]
                if k_at_t is not None:
                    g_seq[:, t, :] = custom_G[torch.arange(B), k_at_t, :]
                    
        logits, boundary_logits, hidden_states = model.generator(idx_cond, g_seq)
        
        last_logits = logits[:, -1, :] / temperature
        last_boundary_logits = boundary_logits[:, -1]
        p_transition = torch.sigmoid(last_boundary_logits)
        
        accumulator += p_transition
        for b in range(B):
            if accumulator[b] >= 1.0:
                active_k[b] = min(active_k[b] + 1, K - 1)
                accumulator[b] -= 1.0
                
        if top_k is not None:
            v, _ = torch.topk(last_logits, min(top_k, last_logits.size(-1)))
            last_logits[last_logits < v[:, [-1]]] = -float('Inf')
            
        probs = F.softmax(last_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1, generator=rng)
        idx = torch.cat((idx, next_token), dim=1)
        waypoint_history.append(active_k.clone())
        
    return idx

def main():
    parser = argparse.ArgumentParser(description="TGL Waypoint Intervention Experiment")
    parser.add_argument('--tgl_path', type=str, required=True, help="Path to best_model_tgl.pt")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running intervention on device: {device}")
    
    # 1. Load tokenizer
    _, _, tokenizer = get_dataset_and_tokenizer(dataset_name="shakespeare", max_seq_len=256)
    
    # 2. Load TGL model
    tgl_path = args.tgl_path
    tgl_model = TGLTransformerV2(
        vocab_size=tokenizer.vocab_size, d_model=1024, num_heads=16,
        d_ff=4096, num_layers=12, max_seq_len=256, K=8,
        planner_layers=3, dropout=0.0
    ).to(device)
    
    ckpt = torch.load(tgl_path, map_location=device)
    tgl_model.load_state_dict(ckpt['model_state_dict'])
    print("TGL model loaded successfully.")
    
    # Define two distinct prompts
    prompt_A = "In a surprising turn of events, the tech giant announced today that it will"
    prompt_B = "The latest medical study published in the journal reveals a promising new treatment for"
    
    tokens_A = torch.tensor([tokenizer.encode(prompt_A)], dtype=torch.long, device=device)
    tokens_B = torch.tensor([tokenizer.encode(prompt_B)], dtype=torch.long, device=device)
    
    # Extract planned waypoints for both prompts
    tgl_model.eval()
    
    # Prompt A waypoints
    embeds_A = tgl_model.generator.token_embed(tokens_A)
    pos_A = torch.arange(0, tokens_A.shape[1], dtype=torch.long, device=device).unsqueeze(0)
    embeds_A = embeds_A + tgl_model.generator.pos_embed(pos_A)
    G_A = tgl_model.planner(embeds_A) # (1, K, d_model)
    
    # Prompt B waypoints
    embeds_B = tgl_model.generator.token_embed(tokens_B)
    pos_B = torch.arange(0, tokens_B.shape[1], dtype=torch.long, device=device).unsqueeze(0)
    embeds_B = embeds_B + tgl_model.generator.pos_embed(pos_B)
    G_B = tgl_model.planner(embeds_B) # (1, K, d_model)
    
    # 3. Generate normal output for Prompt A
    out_normal = generate_tgl_custom(tgl_model, tokens_A, 120, 8, G_A, temperature=0.8, top_k=40)
    text_normal = tokenizer.decode(out_normal[0].tolist())
    print("\n" + "="*50)
    print("ORIGINAL GENERATION (Prompt A + Waypoints G_A):")
    print(text_normal)
    print("="*50)
    
    # 4. Generate intervened output (Replace Waypoints 4, 5, 6 of G_A with G_B's waypoints)
    # We swap waypoints G_A[3], G_A[4], G_A[5] with G_B[3], G_B[4], G_B[5] (medical topic steering)
    G_intervened = G_A.clone()
    G_intervened[0, 3:6, :] = G_B[0, 3:6, :]
    
    out_intervened = generate_tgl_custom(tgl_model, tokens_A, 120, 8, G_intervened, temperature=0.8, top_k=40)
    text_intervened = tokenizer.decode(out_intervened[0].tolist())
    print("\n" + "="*50)
    print("INTERVENED GENERATION (Prompt A + G_A but with G_3..5 replaced by G_B's medical waypoints):")
    print(text_intervened)
    print("="*50)
    
    # 5. Generate normal output for Prompt B (as reference)
    out_ref_B = generate_tgl_custom(tgl_model, tokens_B, 120, 8, G_B, temperature=0.8, top_k=40)
    text_ref_B = tokenizer.decode(out_ref_B[0].tolist())
    print("\n" + "="*50)
    print("REFERENCE GENERATION (Prompt B + Waypoints G_B):")
    print(text_ref_B)
    print("="*50)

if __name__ == '__main__':
    main()
