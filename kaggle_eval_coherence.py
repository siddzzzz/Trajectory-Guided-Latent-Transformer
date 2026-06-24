import os
import re
import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from models import BaselineTransformer, TGLTransformerV2
from dataset import get_dataset_and_tokenizer

# Self-contained evaluation prompts spanning various domains
EVAL_PROMPTS = [
    "In a surprising turn of events, the tech giant announced today that it will",
    "The newly released government report indicates a significant drop in",
    "Following the controversial decision, thousands of protesters gathered outside",
    "Analysts predict that the stock market will see unprecedented volatility after",
    "Local authorities have confirmed that the missing artifact was finally discovered in",
    "The recent summit between the two nations concluded with a historic agreement to",
    "Experts warn that the ongoing climate anomaly could lead to severe disruptions in",
    "The groundbreaking new legislation aims to provide comprehensive support for",
    "In sports news, the underdog team pulled off an incredible upset against",
    "The latest medical study published in the journal reveals a promising new treatment for",
    "The Roman Empire, at its height, spanned across three continents and",
    "Quantum mechanics is a fundamental theory in physics that provides a description of",
    "The Great Barrier Reef, one of the most complex natural ecosystems on Earth,",
    "Alexander Hamilton was an American revolutionary, statesman, and Founding Father of",
    "In computer science, a neural network is a computational model inspired by",
    "The French Revolution was a period of radical political and societal change in France that",
    "Photosynthesis is a process used by plants and other organisms to convert light energy into",
    "The Industrial Revolution, which began in Great Britain in the late 18th century,",
    "Black holes are regions of spacetime exhibiting gravitational acceleration so strong that",
    "The Renaissance was a fervent period of European cultural, artistic, political and"
]

@torch.no_grad()
def generate_baseline(model, prompt_tokens, max_new_tokens, temperature=0.8, top_k=40):
    model.eval()
    device = next(model.parameters()).device
    idx = prompt_tokens.clone().to(device)
    
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.max_seq_len:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
            
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)
        
    return idx

@torch.no_grad()
def generate_tgl(model, prompt_tokens, max_new_tokens, K, temperature=0.8, top_k=40):
    model.eval()
    device = next(model.parameters()).device
    idx = prompt_tokens.clone().to(device)
    
    B, prompt_len = prompt_tokens.shape
    prompt_embeds = model.generator.token_embed(idx)
    pos_prompt = torch.arange(0, prompt_len, dtype=torch.long, device=device).unsqueeze(0)
    prompt_embeds = prompt_embeds + model.generator.pos_embed(pos_prompt)
    G = model.planner(prompt_embeds) # (B, K, d_model)
    
    active_k = torch.zeros(B, dtype=torch.long, device=device)
    accumulator = torch.zeros(B, device=device)
    waypoint_history = [None] * prompt_len
    
    # Track stats for representation analysis
    generator_states = []
    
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
                    g_seq[:, t, :] = G[torch.arange(B), k_at_t, :]
                    
        logits, boundary_logits, hidden_states = model.generator(idx_cond, g_seq)
        
        # Save the final layer hidden states for the generated token
        # hidden_states is expected to be a list of layers, we grab the final layer activation
        # Shape of final layer: (B, seq_len, d_model)
        # We grab the activation at the last time step
        if isinstance(hidden_states, list):
            final_layer_h = hidden_states[-1][:, -1, :] # (B, d_model)
        else:
            final_layer_h = hidden_states[:, -1, :]
        generator_states.append((active_k.clone(), final_layer_h.clone()))
        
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
        next_token = torch.multinomial(probs, num_samples=1)
        
        idx = torch.cat((idx, next_token), dim=1)
        waypoint_history.append(active_k.clone())
        
    return idx, G, generator_states

def split_into_sentences(text):
    # Regex split on sentence terminators
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if len(s.strip()) > 5]

def compute_coherence_metrics(generations, model, tokenizer):
    """
    Computes local and global semantic coherence using dense learned token embedding averages.
    """
    local_coherences = []
    global_coherences = []
    
    # Extract learned token embedding layer
    if hasattr(model, 'generator'):
        embed_layer = model.generator.token_embed
    else:
        embed_layer = model.token_embed
        
    device = next(model.parameters()).device
    
    for text in generations:
        sentences = split_into_sentences(text)
        if len(sentences) < 3:
            continue
            
        sentence_embeds = []
        for s in sentences:
            tokens = tokenizer.encode(s)
            if not tokens:
                continue
            with torch.no_grad():
                token_tensor = torch.tensor([tokens], dtype=torch.long, device=device)
                embeds = embed_layer(token_tensor).squeeze(0) # (seq_len, d_model)
                mean_embed = embeds.mean(dim=0) # (d_model,)
                sentence_embeds.append(mean_embed)
                
        if len(sentence_embeds) < 3:
            continue
            
        # 1. Local Semantic Coherence (LSC): consecutive sentence cosine similarity
        similarities = []
        for i in range(len(sentence_embeds) - 1):
            sim = F.cosine_similarity(sentence_embeds[i].unsqueeze(0), sentence_embeds[i+1].unsqueeze(0), dim=-1).item()
            similarities.append(sim)
        local_coherences.append(np.mean(similarities))
        
        # 2. Global Semantic Coherence (GSC): Start-to-End paragraph similarity
        n_sent = len(sentence_embeds)
        c_size = max(1, n_sent // 4)
        
        start_embed = torch.stack(sentence_embeds[:c_size]).mean(dim=0)
        end_embed = torch.stack(sentence_embeds[-c_size:]).mean(dim=0)
        
        g_sim = F.cosine_similarity(start_embed.unsqueeze(0), end_embed.unsqueeze(0), dim=-1).item()
        global_coherences.append(g_sim)
        
    return (
        np.mean(local_coherences) if local_coherences else 0.0,
        np.std(local_coherences) if local_coherences else 0.0,
        np.mean(global_coherences) if global_coherences else 0.0,
        np.std(global_coherences) if global_coherences else 0.0
    )

def main():
    parser = argparse.ArgumentParser(description="Kaggle Autoregressive Coherence Evaluation Script")
    parser.add_argument('--baseline_path', type=str, required=True, help="Path to best_model_baseline.pt")
    parser.add_argument('--tgl_path', type=str, required=True, help="Path to best_model_tgl.pt")
    parser.add_argument('--dataset', type=str, default='wikitext103')
    parser.add_argument('--max_new_tokens', type=int, default=200, help="Number of tokens to generate")
    parser.add_argument('--K', type=int, default=8, help="Waypoint count")
    parser.add_argument('--d_model', type=int, default=1024)
    parser.add_argument('--num_heads', type=int, default=16)
    parser.add_argument('--d_ff', type=int, default=4096)
    parser.add_argument('--tgl_layers', type=int, default=12, help="Layers in TGL generator")
    parser.add_argument('--baseline_layers', type=int, default=24, help="Layers in baseline decoder")
    parser.add_argument('--planner_layers', type=int, default=3)
    parser.add_argument('--max_seq_len', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--top_k', type=int, default=40)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Executing evaluations on device: {device}")

    # 1. Load tokenizer
    _, _, tokenizer = get_dataset_and_tokenizer(dataset_name=args.dataset, max_seq_len=args.max_seq_len)
    
    # 2. Instantiate and load Baseline
    print("Loading Baseline model...")
    baseline_model = BaselineTransformer(
        vocab_size=tokenizer.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
        d_ff=args.d_ff, num_layers=args.baseline_layers, max_seq_len=args.max_seq_len, dropout=0.0
    ).to(device)
    
    try:
        b_ckpt = torch.load(args.baseline_path, map_location=device)
        baseline_model.load_state_dict(b_ckpt['model_state_dict'])
        print("Baseline model loaded successfully.")
    except Exception as e:
        print(f"Error loading Baseline checkpoint: {e}")
        return

    # 3. Instantiate and load TGL
    print("Loading TGL model...")
    tgl_model = TGLTransformerV2(
        vocab_size=tokenizer.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
        d_ff=args.d_ff, num_layers=args.tgl_layers, max_seq_len=args.max_seq_len, K=args.K,
        planner_layers=args.planner_layers, dropout=0.0
    ).to(device)
    
    try:
        t_ckpt = torch.load(args.tgl_path, map_location=device)
        tgl_model.load_state_dict(t_ckpt['model_state_dict'])
        print("TGL model loaded successfully.")
    except Exception as e:
        print(f"Error loading TGL checkpoint: {e}")
        return

    # 4. Generate outputs
    print("\nStarting autoregressive text generation for evaluations...")
    baseline_generations = []
    tgl_generations = []
    
    # Stat accumulators for representation alignment
    all_traj_cosine_similarities = []
    all_waypoint_variances = []
    
    planning_viz_samples = []

    for idx, prompt in enumerate(EVAL_PROMPTS):
        print(f" Evaluating prompt {idx+1}/{len(EVAL_PROMPTS)}: '{prompt[:40]}...'")
        prompt_tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        
        # Baseline Generation
        base_out = generate_baseline(baseline_model, prompt_tokens, args.max_new_tokens, args.temperature, args.top_k)
        base_text = tokenizer.decode(base_out[0].tolist())
        baseline_generations.append(base_text)
        
        # TGL Generation
        tgl_out, G, gen_states = generate_tgl(tgl_model, prompt_tokens, args.max_new_tokens, args.K, args.temperature, args.top_k)
        tgl_text = tokenizer.decode(tgl_out[0].tolist())
        tgl_generations.append(tgl_text)
        
        # Analyze hidden state alignment
        # Group generator states by chunk k to compute mean H_k
        chunk_states = {k: [] for k in range(args.K)}
        for active_k, state in gen_states:
            k_val = active_k[0].item()
            chunk_states[k_val].append(state[0])
            
        mean_H = []
        valid_G = []
        for k in range(args.K):
            if len(chunk_states[k]) > 0:
                mean_H.append(torch.stack(chunk_states[k]).mean(dim=0))
                valid_G.append(G[0, k, :])
                
        if len(mean_H) > 1:
            mean_H = torch.stack(mean_H) # (active_K, d_model)
            valid_G = torch.stack(valid_G) # (active_K, d_model)
            
            # Project waypoints through contrastive forecasting projection head
            with torch.no_grad():
                valid_G_proj = tgl_model.forecasting_head(valid_G.unsqueeze(0)).squeeze(0)
            
            # Normalization
            norm_H = F.normalize(mean_H, p=2, dim=-1)
            norm_G = F.normalize(valid_G_proj, p=2, dim=-1)
            
            # Compute diagonal cosine similarity
            cos_sims = (norm_H * norm_G).sum(dim=-1).cpu().numpy()
            all_traj_cosine_similarities.extend(cos_sims)
            
            # Compute variance of waypoints to confirm no static collapse
            waypoint_vars = G[0].var(dim=0).mean().item()
            all_waypoint_variances.append(waypoint_vars)
            
        # Collect qualitative visualization sample
        if idx < 3:
            # Segment the generated text into chunks matching the active_k markers
            text_by_chunk = {k: [] for k in range(args.K)}
            # Find boundaries by decoding token-by-token alongside active_k history
            decoded_tokens = tgl_out[0].tolist()
            prompt_len = prompt_tokens.shape[1]
            
            for t_idx in range(prompt_len, len(decoded_tokens)):
                hist_t = t_idx - prompt_len
                # Fetch corresponding active_k at step
                if hist_t < len(gen_states):
                    k_val = gen_states[hist_t][0][0].item()
                    text_by_chunk[k_val].append(decoded_tokens[t_idx])
            
            chunk_texts = {}
            for k in range(args.K):
                if text_by_chunk[k]:
                    chunk_texts[k] = tokenizer.decode(text_by_chunk[k])
                else:
                    chunk_texts[k] = ""
                    
            planning_viz_samples.append({
                'prompt': prompt,
                'baseline_text': base_text,
                'tgl_text': tgl_text,
                'chunk_texts': chunk_texts
            })

    # 5. Compute Coherence
    base_lsc_mean, base_lsc_std, base_gsc_mean, base_gsc_std = compute_coherence_metrics(baseline_generations, baseline_model, tokenizer)
    tgl_lsc_mean, tgl_lsc_std, tgl_gsc_mean, tgl_gsc_std = compute_coherence_metrics(tgl_generations, tgl_model, tokenizer)
    
    mean_alignment = np.mean(all_traj_cosine_similarities) if all_traj_cosine_similarities else 0.0
    mean_wp_var = np.mean(all_waypoint_variances) if all_waypoint_variances else 0.0

    print("\n" + "="*50)
    print("--- QUANTITATIVE EVALUATION REPORT ---")
    print("="*50)
    print(f"Local Semantic Coherence (Sentence Cosine similarity):")
    print(f"  - Baseline Model : {base_lsc_mean:.4f} +- {base_lsc_std:.4f}")
    print(f"  - TGL Model      : {tgl_lsc_mean:.4f} +- {tgl_lsc_std:.4f} (Higher is better)")
    print(f"Global Semantic Coherence (Start-to-End paragraph similarity):")
    print(f"  - Baseline Model : {base_gsc_mean:.4f} +- {base_gsc_std:.4f}")
    print(f"  - TGL Model      : {tgl_gsc_mean:.4f} +- {tgl_gsc_std:.4f} (Higher is better)")
    print(f"\nRepresentation Alignment Analysis (Detached Symbiosis):")
    print(f"  - Mean Cosine Similarity sim(G_k, H_k) : {mean_alignment:.4f}")
    print(f"  - Planner Waypoint Space Variance      : {mean_wp_var:.6f} (Non-zero validates no posterior collapse)")
    print("="*50)

    # Save results to file
    results = {
        'base_local_coherence': float(base_lsc_mean),
        'base_local_coherence_std': float(base_lsc_std),
        'base_global_coherence': float(base_gsc_mean),
        'base_global_coherence_std': float(base_gsc_std),
        'tgl_local_coherence': float(tgl_lsc_mean),
        'tgl_local_coherence_std': float(tgl_lsc_std),
        'tgl_global_coherence': float(tgl_gsc_mean),
        'tgl_global_coherence_std': float(tgl_gsc_std),
        'mean_state_alignment': float(mean_alignment),
        'waypoint_variance': float(mean_wp_var)
    }
    
    with open('coherence_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    print("\nResults successfully saved to coherence_results.json")

    # 6. Print Planning Visualizations
    print("\n" + "="*50)
    print("--- PLANNING VISUALIZATION SAMPLES ---")
    print("="*50)
    for sample in planning_viz_samples:
        print(f"\nPROMPT: '{sample['prompt']}'")
        print("-" * 30)
        for k in range(args.K):
            if sample['chunk_texts'][k]:
                snippet = sample['chunk_texts'][k].replace('\n', ' ').strip()
                print(f" [Waypoint G_{k+1}] -> Generated chunk: \"{snippet[:100]}...\"")
        print("="*50)

if __name__ == '__main__':
    main()
