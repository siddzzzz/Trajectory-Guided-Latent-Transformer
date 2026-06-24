import argparse
import torch
import matplotlib.pyplot as plt
import os
import json
import numpy as np
from models import TGLTransformerV2

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--d_model', type=int, default=1024)
    parser.add_argument('--num_heads', type=int, default=16)
    parser.add_argument('--d_ff', type=int, default=4096)
    parser.add_argument('--num_layers', type=int, default=12)
    parser.add_argument('--planner_layers', type=int, default=3)
    parser.add_argument('--K', type=int, default=8)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Loading TGL_V2 Model...")
    
    # Vocab size doesn't matter for looking at FiLM weights
    model = TGLTransformerV2(
        vocab_size=50257, d_model=args.d_model, num_heads=args.num_heads,
        d_ff=args.d_ff, num_layers=args.num_layers, max_seq_len=256, K=args.K, 
        planner_layers=args.planner_layers, dropout=0.0
    ).to(device)
    
    checkpoint = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print("Extracting FiLM Layer Weight Magnitudes...")
    intensities_attn = []
    intensities_ffn = []
    
    for i in range(args.num_layers):
        layer = model.generator.layers[i]
        
        # Calculate mean absolute magnitude of the weights mapping G -> Gamma/Beta
        w1_mag = layer.film_1.weight.abs().mean().item()
        w2_mag = layer.film_2.weight.abs().mean().item()
        
        intensities_attn.append(w1_mag)
        intensities_ffn.append(w2_mag)
        
    layers = np.arange(1, args.num_layers + 1)
    
    plt.figure(figsize=(10, 6))
    bar_width = 0.35
    
    plt.bar(layers - bar_width/2, intensities_attn, width=bar_width, label='FiLM (Attention)', color='royalblue')
    plt.bar(layers + bar_width/2, intensities_ffn, width=bar_width, label='FiLM (FFN)', color='coral')
    
    plt.title("Modulation Intensity of Latent Planner Across Generator Layers")
    plt.xlabel("Generator Layer Depth")
    plt.ylabel("Mean Absolute Weight Magnitude (|W|)")
    plt.xticks(layers)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    os.makedirs("plots", exist_ok=True)
    plt.tight_layout()
    plt.savefig("plots/film_intensity.png", dpi=300)
    print("Saved Modulation Intensity graph to plots/film_intensity.png")
    
    # Save raw data for replotting later
    raw_data = {
        "layers": layers.tolist(),
        "intensities_attn": intensities_attn,
        "intensities_ffn": intensities_ffn
    }
    with open("plots/film_intensity_data.json", "w") as f:
        json.dump(raw_data, f, indent=4)
    print("Saved raw data to plots/film_intensity_data.json")

if __name__ == "__main__":
    main()
