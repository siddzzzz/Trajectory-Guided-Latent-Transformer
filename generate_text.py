import os
import math
import torch
import torch.nn.functional as F
import argparse
import sys
from models import BaselineTransformer, TGLTransformer, TGLTransformerV2
from dataset import get_dataset_and_tokenizer

@torch.no_grad()
def generate_baseline(model, prompt_tokens, max_new_tokens, temperature=0.8, top_k=40, repetition_penalty=1.0):
    model.eval()
    device = next(model.parameters()).device
    idx = prompt_tokens.clone().to(device)
    
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.max_seq_len:]
        logits, _ = model(idx_cond)
        
        logits = logits[:, -1, :] / temperature
        
        # Apply repetition penalty
        if repetition_penalty != 1.0:
            for i in range(idx.size(0)):
                for token in set(idx[i].tolist()):
                    if logits[i, token] < 0:
                        logits[i, token] *= repetition_penalty
                    else:
                        logits[i, token] /= repetition_penalty
                        
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
            
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)
        
    return idx

@torch.no_grad()
def generate_tgl(model, prompt_tokens, max_new_tokens, K, temperature=0.8, top_k=40, repetition_penalty=1.0):
    model.eval()
    device = next(model.parameters()).device
    
    # 1. Pad prompt ONLY for the planner to match exactly what it expects
    training_prompt_len = 64
    B, orig_prompt_len = prompt_tokens.shape
    
    if orig_prompt_len < training_prompt_len:
        pad_len = training_prompt_len - orig_prompt_len
        pad_tensor = torch.full((B, pad_len), 50256, dtype=torch.long, device=device)
        planner_idx = torch.cat([pad_tensor, prompt_tokens.to(device)], dim=1)
    elif orig_prompt_len > training_prompt_len:
        planner_idx = prompt_tokens[:, -training_prompt_len:].clone().to(device)
    else:
        planner_idx = prompt_tokens.clone().to(device)
        
    # The generator should process the raw, unpadded prompt to avoid continuous-text mismatch
    idx = prompt_tokens.clone().to(device)
    prompt_len = orig_prompt_len
    
    # Run the Planner on padded tokens to get waypoints G: (B, K, d_model)
    prompt_embeds = model.generator.token_embed(planner_idx)
    pos_prompt = torch.arange(0, training_prompt_len, dtype=torch.long, device=device).unsqueeze(0)
    prompt_embeds = prompt_embeds + model.generator.pos_embed(pos_prompt)
    G = model.planner(prompt_embeds)
    
    # Match training exactly: Fixed C chunks
    training_prompt_len = 64
    L_r = model.max_seq_len - training_prompt_len
    C = math.ceil(L_r / K)
    
    for step in range(max_new_tokens):
        N = idx.size(1)
        if N > model.max_seq_len:
            idx_cond = idx[:, -model.max_seq_len:]
            curr_prompt_len = max(0, prompt_len - (N - model.max_seq_len))
        else:
            idx_cond = idx
            curr_prompt_len = prompt_len
            
        g_seq = torch.zeros(B, idx_cond.size(1), model.d_model, device=device)
        for t in range(idx_cond.size(1)):
            abs_t = N - idx_cond.size(1) + t
            
            if abs_t >= prompt_len:
                t_resp = abs_t - prompt_len
                k = min(t_resp // C, K - 1)
                
                # Apply Smooth Continuous Interpolation to match training phase
                if k == 0:
                    g_seq[:, t, :] = G[:, 0, :]
                else:
                    alpha = (t_resp - k * C) / C
                    g_seq[:, t, :] = (1.0 - alpha) * G[:, k - 1, :] + alpha * G[:, k, :]
                            
        # 3. Model forward pass
        logits, _, _ = model.generator(idx_cond, g_seq)
        
        last_logits = logits[:, -1, :] / temperature
        
        # Apply repetition penalty
        if repetition_penalty != 1.0:
            for i in range(idx.size(0)):
                for token in set(idx[i].tolist()):
                    if last_logits[i, token] < 0:
                        last_logits[i, token] *= repetition_penalty
                    else:
                        last_logits[i, token] /= repetition_penalty
        
        # Sample next token
        if top_k is not None:
            v, _ = torch.topk(last_logits, min(top_k, last_logits.size(-1)))
            last_logits[last_logits < v[:, [-1]]] = -float('Inf')
            
        probs = F.softmax(last_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        idx = torch.cat((idx, next_token), dim=1)
        
    return idx

def main():
    parser = argparse.ArgumentParser(description="Generate text using trained models")
    parser.add_argument('--dataset', type=str, default='wikitext2')
    parser.add_argument('--prompt', type=str, default="The early development of the novel in the United States was deeply influenced by")
    parser.add_argument('--max_new_tokens', type=int, default=120)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--top_k', type=int, default=40)
    parser.add_argument('--repetition_penalty', type=float, default=1.2, help="Penalty for repeating tokens. 1.0 means no penalty.")
    parser.add_argument('--output_file', type=str, default="generation_results.txt", help="File to save the generated text")
    
    # Model config (must match training exactly)
    parser.add_argument('--max_seq_len', type=int, default=256)
    parser.add_argument('--K', type=int, default=8)
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--d_ff', type=int, default=1024)
    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--baseline_num_layers', type=int, default=None, help="If the baseline was made deeper to match params, specify its layers here")
    parser.add_argument('--experiment_name', type=str, default='', help="Subdirectory for this run to avoid overwriting (e.g. run_02)")
    parser.add_argument('--baseline_ckpt', type=str, default=None, help="Direct path to baseline checkpoint file")
    parser.add_argument('--tgl_ckpt', type=str, default=None, help="Direct path to tgl checkpoint file")
    parser.add_argument('--model_type', type=str, default='all', help="Which model to evaluate: baseline, tgl, tgl_v2, or all")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading tokenizer for {args.dataset}...")
    _, _, tokenizer = get_dataset_and_tokenizer(dataset_name=args.dataset, max_seq_len=args.max_seq_len)
    
    prompts = [
        # News & Current Events style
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
        
        # Wikipedia / Fact-style
        "The Roman Empire, at its height, spanned across three continents and",
        "Quantum mechanics is a fundamental theory in physics that provides a description of",
        "The Great Barrier Reef, one of the most complex natural ecosystems on Earth,",
        "Alexander Hamilton was an American revolutionary, statesman, and Founding Father of",
        "In computer science, a neural network is a computational model inspired by",
        "The French Revolution was a period of radical political and societal change in France that",
        "Photosynthesis is a process used by plants and other organisms to convert light energy into",
        "The Industrial Revolution, which began in Great Britain in the late 18th century,",
        "Black holes are regions of spacetime exhibiting gravitational acceleration so strong that",
        "The Renaissance was a fervent period of European cultural, artistic, political and",
        
        # Blog & Opinion style
        "I've been using this new productivity method for a month, and I have to say",
        "Top 10 reasons why you should absolutely avoid visiting this popular tourist destination:",
        "When it comes to choosing the right programming language for your startup,",
        "My journey into minimalism started three years ago when I realized that",
        "If you want to bake the perfect sourdough bread, the most important ingredient is",
        "Here is why the latest blockbuster movie completely failed to live up to the hype:",
        "The secret to a successful morning routine isn't waking up at 5 AM, but rather",
        "I finally deleted all my social media accounts for a week, and the results were",
        "Investing in cryptocurrency might seem terrifying for beginners, but the reality is",
        "Why everyone is completely wrong about the future of remote work:",
        
        # Narrative & Story style
        "The rain battered against the window of the old cabin as the detective",
        "She found the glowing crystal buried deep inside the cave, pulsing with a",
        "\"I told you never to come back here,\" the old man whispered, his eyes",
        "The spaceship's alarms began blaring just as they entered the uncharted asteroid field.",
        "He opened the dusty journal, and the first sentence immediately caught his eye:",
        "As the clock struck midnight, the heavy oak doors of the mansion slowly",
        "The dragon circled the burning village one last time before it finally",
        "\"We only have three minutes before the reactor goes critical!\" she shouted over",
        "The mysterious stranger walked into the crowded tavern, instantly silencing the",
        "When the ancient spell was finally broken, the entire kingdom suddenly",
        
        # Forum / Social Media style
        "Am I the only one who thinks that the ending of that series was completely",
        "Can someone please explain to me why everyone is so obsessed with",
        "I just had the worst experience at the DMV today. First of all,",
        "Unpopular opinion: pizza is highly overrated and here is exactly why.",
        "Need advice: my roommate refuses to clean the kitchen and I am about to",
        "Just saw the most incredible sunset at the beach today. It made me realize that",
        "What is the absolute best video game of all time and why is it",
        "AITA for refusing to attend my sister's wedding because she wouldn't let me",
        "I've been trying to learn guitar for six months now, and my biggest struggle is",
        "Does anyone else remember that weird cartoon from the 90s where"
    ]
    
    # Initialize output file
    with open(args.output_file, 'w', encoding='utf-8') as f:
        f.write("GENERATION ABLATION RESULTS\n")
        f.write("="*50 + "\n")
        
    print(f"Generations will be saved to: {args.output_file}")
    
    # Process requested models
    models_to_run = ['tgl_v2', 'baseline'] if args.model_type == 'all' else [args.model_type]
    for m_type in models_to_run:
        print("\n" + "="*80)
        print(f"Loading {m_type.upper()} model...")
        print("="*80)
        
        if m_type == 'baseline':
            b_layers = args.baseline_num_layers if args.baseline_num_layers is not None else args.num_layers
            model = BaselineTransformer(
                vocab_size=tokenizer.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
                d_ff=args.d_ff, num_layers=b_layers, max_seq_len=args.max_seq_len, dropout=0.0
            ).to(device)
            if args.baseline_ckpt:
                ckpt = args.baseline_ckpt
            else:
                ckpt_dir = os.path.join("checkpoints", args.experiment_name) if args.experiment_name else "checkpoints"
                ckpt = os.path.join(ckpt_dir, args.dataset, "best_model_baseline.pt")
        elif m_type == 'tgl_v2':
            model = TGLTransformerV2(
                vocab_size=tokenizer.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
                d_ff=args.d_ff, num_layers=args.num_layers, max_seq_len=args.max_seq_len, K=args.K, dropout=0.0
            ).to(device)
            if args.tgl_ckpt:
                ckpt = args.tgl_ckpt
            else:
                ckpt_dir = os.path.join("checkpoints", args.experiment_name) if args.experiment_name else "checkpoints"
                ckpt = os.path.join(ckpt_dir, args.dataset, "best_model_tgl_v2.pt")
        else:
            model = TGLTransformer(
                vocab_size=tokenizer.vocab_size, d_model=args.d_model, num_heads=args.num_heads,
                d_ff=args.d_ff, num_layers=args.num_layers, max_seq_len=args.max_seq_len, K=args.K, dropout=0.0
            ).to(device)
            if args.tgl_ckpt:
                ckpt = args.tgl_ckpt
            else:
                ckpt_dir = os.path.join("checkpoints", args.experiment_name) if args.experiment_name else "checkpoints"
                ckpt = os.path.join(ckpt_dir, args.dataset, "best_model_tgl.pt")
            
        if not os.path.exists(ckpt):
            print(f"Error: Could not find checkpoint {ckpt}")
            continue
            
        checkpoint = torch.load(ckpt, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        with open(args.output_file, 'a', encoding='utf-8') as f:
            f.write(f"\n{'='*80}\n")
            f.write(f"MODEL: {m_type.upper()}\n")
            f.write(f"{'='*80}\n\n")
            
        from tqdm import tqdm
        for p_idx, prompt in enumerate(tqdm(prompts, desc=f"Generating with {m_type.upper()}")):
            prompt_tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
            
            if m_type == 'baseline':
                out = generate_baseline(model, prompt_tokens, args.max_new_tokens, args.temperature, args.top_k, args.repetition_penalty)
            else:
                out = generate_tgl(model, prompt_tokens, args.max_new_tokens, args.K, args.temperature, args.top_k, args.repetition_penalty)
                
            generated_text = tokenizer.decode(out[0].tolist())
            
            # Write to file instead of terminal
            with open(args.output_file, 'a', encoding='utf-8') as f:
                f.write(f"--- Prompt {p_idx + 1}/{len(prompts)} ---\n")
                f.write(f"PROMPT: '{prompt}'\n")
                f.write(f"[OUTPUT]\n")
                f.write(generated_text + "\n")
                f.write("-" * 50 + "\n\n")

if __name__ == '__main__':
    main()
