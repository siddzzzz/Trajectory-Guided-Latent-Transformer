# Trajectory-Guided Latent Transformer (TGL)

[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

Official repository for **Trajectory-Guided Latent Transformer (TGL)**, a hierarchical, planning-based language modeling framework that decouples macroscopic future planning from local token decoding. 

TGL introduces a non-causal **Latent Planner** that forecasts future semantic states as continuous trajectory waypoints. A shallow **Generator Decoder** then decodes text conditioned on these waypoints using Feature-wise Linear Modulation (FiLM). To prevent posterior collapse without the memory overhead of duplicate momentum models, TGL introduces **Detached Symbiosis**, a self-supervised contrastive forecasting objective leveraging stop-gradient operators.

---

## 📖 Table of Contents
1. [Abstract & Overview](#-abstract--overview)
2. [Key Architecture & Mathematics](#-key-architecture--mathematics)
3. [Repository Layout](#-repository-layout)
4. [Installation & Setup](#-installation--setup)
5. [Execution Guide](#-execution-guide)
   - [Training](#training)
   - [Resuming Interrupted Runs](#resuming-interrupted-runs)
   - [Evaluating Perplexity & Speed](#evaluating-perplexity--speed)
   - [Intervention Experiments](#intervention-experiments)
6. [Quantitative & Qualitative Results](#-quantitative--qualitative-results)
   - [Perplexity & KV Cache Trade-offs](#perplexity--kv-cache-trade-offs)
   - [Unified Ablation & Coherence Studies](#unified-ablation--coherence-studies)
   - [Human Evaluation Preferences](#human-evaluation-preferences)
   - [Qualitative Waypoint Steering](#qualitative-waypoint-steering)
7. [Visualizations & Plots](#-visualizations--plots)
8. [License](#-license)

---

## 📖 Abstract & Overview

Modern autoregressive language models scaling to billions of parameters are highly fluent in local syntax but prone to global topic drift, repetitive loops, and narrative collapse in long-form generation. By generating text strictly token-by-token using maximum likelihood, standard architectures lack macroscopic planning. 

TGL bridges this gap by mimicking the human planning-then-writing workflow:
* **Plan-Then-Decode Framework**: We divide generation into macroscopic trajectory forecasting (continuous latent waypoints) and local syntactic realization (discrete token decoding).
* **Decoupled Architecture**: An auxiliary **Latent Planner** reads prompt prefixes bidirectionally to output $K$ continuous latent waypoints. A shallow **Generator Decoder** (halved in depth compared to baselines) decodes tokens conditioned on these waypoints.
* **Inference-Time Memory Savings**: Halving the generator's depth results in a **50% reduction in Key-Value (KV) cache memory footprint** during inference, dramatically increasing serving throughput.
* **Detached Symbiosis**: Posterior collapse is resolved by optimizing the Latent Planner using an InfoNCE forecasting loss against detached, future representation states of the generator. This stop-gradient formulation completely avoids the 2x VRAM footprint of Exponential Moving Average (EMA) teacher networks.

---

## 🏗️ Key Architecture & Mathematics

```
                  ┌────────────────────────┐
                  │      Prompt prefix     │
                  └───────────┬────────────┘
                              ▼
                  ┌────────────────────────┐
                  │ Bidirectional Encoder  │
                  └───────────┬────────────┘
                              ▼
                  ┌────────────────────────┐
                  │   Trajectory Decoder   │◄─── Trajectory Queries
                  └───────────┬────────────┘
                              ▼
                  ┌────────────────────────┐
                  │   Continuous Waypoints │
                  │ G = {G_1, G_2, ..., G_K}
                  └───────────┬────────────┘
                              ▼
                     [ FiLM Projection ] (gamma, beta)
                              │
                              ▼ (Modulates deeper layers)
                  ┌────────────────────────┐
                  │   Generator Decoder    │◄─── Causal Context
                  │   (Layers 7 to 12)     │
                  └───────────┬────────────┘
                              ▼
                  ┌────────────────────────┐
                  │    Decoded Token       │
                  └────────────────────────┘
```

### 1. Latent Planner
Given a prompt prefix $P = \{x_1, \dots, x_p\}$ and learnable trajectory queries $Q_{traj} \in \mathbb{R}^{K \times d_{model}}$, the planner encodes the prompt bidirectionally and decodes waypoints $G_k$ causally:
$$\begin{aligned}
H_{P} &= \text{Encoder}(E_P) \\
Q_k &= Q_{traj, k} + \text{PE}(k) \\
z_k &= \text{DecoderLayer}(Q_{\le k}, H_P) \\
G_k &= W_{proj} z_k + b_{proj}
\end{aligned}$$

### 2. Trajectory-Guided Generation via FiLM
The target continuation $C = \{x_{p+1}, \dots, x_N\}$ is split into $K$ segments. For a token $x_t$ in segment $k$, continuous guidance is injected at LayerNorm steps in deeper generator layers:
$$\begin{aligned}
\gamma_{k,l} &= W_{\gamma, l} G_k + b_{\gamma, l}, \quad \beta_{k,l} = W_{\beta, l} G_k + b_{\beta, l} \\
X_{\text{mod}} &= \text{LayerNorm}(X) \odot (1 + \gamma_{k,l}) + \beta_{k,l}
\end{aligned}$$

### 3. Detached Symbiosis
For segment $k$ spanning tokens $t_{\text{start}}$ to $t_{\text{end}}$, the generator's final layer hidden state $h_t$ is mean-pooled to compute target state $H_k$:
$$H_k = \frac{1}{t_{\text{end}} - t_{\text{start}} + 1} \sum_{t=t_{\text{start}}}^{t_{\text{end}}} h_t$$
We project waypoints $G_k$ and targets $H_k$ into a shared space. Letting $s(k, j) = \text{sim}(f_\theta(G_k), h_\phi(\text{sg}[H_j]))$, the planner is aligned to the generator's trajectory via an InfoNCE forecasting loss:
$$\mathcal{L}_{\text{forecast}} = -\sum_{k=1}^{K} \log \frac{\exp(s(k, k)/\tau)}{\sum_{j=1}^{K} \exp(s(k, j)/\tau)}$$
where $\text{sg}[\cdot]$ denotes the stop-gradient operator. This prevents the generator representation space from collapsing and eliminates the need for momentum models.

---

## 📂 Repository Layout

```text
Trajectory-Guided-Latent-Transformer/
├── models/
│   ├── baseline_transformer.py   # Standard GPT-2 style causal baseline model
│   ├── tgl_transformer.py        # TGL V1 architecture (EMA-based contrastive loss)
│   └── tgl_transformer_v2.py     # TGL V2 architecture (Detached Symbiosis, stop-gradient)
│
├── dataset.py                     # HuggingFace integration, tokenization, & dataset splits
├── train.py                       # Robust multi-GPU trainer supporting checkpoint resumption
├── evaluate.py                    # Generation logic, perplexity evaluation, and text sampler
├── compare_inference.py           # Profiles inference generation speed and peak VRAM memory
├── benchmark.py                   # Custom script for zero-shot perplexity, corruptions, & shuffling
├── test_intervention.py           # Script running custom waypoint causal steering experiments
├── kaggle_eval_coherence.py       # TF-IDF & sentence embedding semantic coherence evaluations
├── eval_repetition_trends.py      # Evaluates duplicate 4-gram repetition rate over response lengths
│
├── plot_pareto_frontier.py        # Generates Pareto plot (Val Perplexity vs. KV Cache Size)
├── plot_results.py                # Visualizes training losses and model validation metrics
├── analyze_planner.py             # Computes representation alignment & waypoint variance
├── analyze_film_intensity.py      # Measures layer-by-layer modulation weight magnitudes
├── analyze_prompt_sensitivity.py  # Measures performance metrics across prompt prefix lengths
├── efficiency_analysis.py         # Profiles parameter distribution & active parameter sizes
│
├── plots/                         # Generated experimental figures & trend plots
└── paper/                         # AAAI 2027 paper sources, checklist, and figures
```

---

## ⚙️ Installation & Setup

Ensure you have Python 3.8+ and PyTorch installed with CUDA support. Ampere or Hopper architecture GPUs (e.g., L4, A100) are recommended to leverage `bfloat16` acceleration.

```bash
# Clone the repository
git clone https://github.com/siddzzzz/Trajectory-Guided-Latent-Transformer.git
cd Trajectory-Guided-Latent-Transformer

# Install required dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets tqdm scikit-learn matplotlib
```

---

## 🚀 Execution Guide

### Training

The `train.py` script includes advanced features such as automatic gradient accumulation, `bfloat16` mixed precision, LayerNorm-FiLM zero-initialization, and weight decay exclusions.

#### A. Standard GPT-2 Baseline (24 Layers)
```bash
python train.py --model_type baseline --dataset openwebtext-10 --epochs 1 --batch_size 16 --accumulate_steps 16 --lr 2e-4 --max_seq_len 256 --d_model 1024 --num_heads 16 --d_ff 4096 --num_layers 24 --checkpoint_dir checkpoints/openwebtext/baseline --metrics_file metrics_baseline.json
```

#### B. TGL V2 with Detached Symbiosis (12 Generator Layers + 3 Planner Layers)
```bash
python train.py --model_type tgl_v2 --dataset openwebtext-10 --epochs 1 --batch_size 16 --accumulate_steps 16 --lr 2e-4 --max_seq_len 256 --d_model 1024 --num_heads 16 --d_ff 4096 --num_layers 12 --K 8 --checkpoint_dir checkpoints/openwebtext/tgl_v2 --metrics_file metrics_tgl_v2.json
```

### Resuming Interrupted Runs

If a training run is terminated, simply run the **exact same command** without the `--restart_fresh` flag. The training script will automatically:
1. Locate the latest checkpoint `latest_checkpoint_<model_type>.pt`.
2. Re-load the model weights, optimizer state, and loss scale parameters.
3. Fast-forward the dataset iterator using `ResumableRandomSampler` to the exact step where it was interrupted.
4. Align the learning rate scheduler to the correct step in its cosine curve.

### Evaluating Perplexity & Speed

#### A. Running Zero-Shot Benchmarks
Evaluate perplexity and test waypoint order corruptions (e.g., Shuffling, Zeroing):
```bash
python benchmark.py --model_type tgl_v2 --ckpt checkpoints/openwebtext/tgl_v2/openwebtext-10/best_model_tgl_v2.pt --ablation_mode shuffle
```

#### B. Inference & VRAM Speed Profiling
Measure tokens/second and VRAM usage comparing a standard 24-layer baseline with TGL:
```bash
python compare_inference.py --baseline_num_layers 24 --num_layers 12 --max_seq_len 256 --K 8
```

#### C. Semantic Coherence Evaluation
Evaluate Local Semantic Coherence (LSC) and Global Semantic Coherence (GSC):
```bash
python kaggle_eval_coherence.py --tgl_path checkpoints/openwebtext/tgl_v2/openwebtext-10/best_model_tgl_v2.pt
```

### Intervention Experiments

Validate causal steering by swapping planned waypoints at inference time:
```bash
python test_intervention.py --tgl_path checkpoints/openwebtext/tgl_v2/openwebtext-10/best_model_tgl_v2.pt
```

---

## 📊 Quantitative & Qualitative Results

### Perplexity & KV Cache Trade-offs

The following table summarizes validation perplexity on OpenWebText alongside KV cache requirements at $N=512$ context length.

| Model Configuration | Active Params | Perplexity | KV Cache (FP16) | Relative Cache Savings |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (24-layer) | 353M | $24.84 \pm 0.28$ | 48.0 MB | 0% |
| Standard 12-layer Decoder | 227M | $\sim 33.50$ | 24.0 MB | 50% |
| **TGL V2 (Ours, 12-layer)** | **343M** | $\mathbf{27.56 \pm 0.32}$ | **24.0 MB** | **50%** |

*TGL recovers 5.94 perplexity points over a depth-matched standard decoder, matching baseline syntax quality while saving 50% KV cache memory.*

---

### Unified Ablation & Coherence Studies

All auxiliary performance dimensions, temporal granularities, and corruption experiments are unified below:

| Dimension | Metric / Condition | Baseline | TGL V2 (Ours) |
| :--- | :--- | :---: | :---: |
| **Semantic Coherence** | Local Semantic Coherence (LSC) $\uparrow$ | $0.7731 \pm 0.0830$ | $\mathbf{0.8025 \pm 0.0659}$ |
| *(20 Prompts, 150 Tokens)* | Global Semantic Coherence (GSC) $\uparrow$ | $0.7237 \pm 0.1185$ | $\mathbf{0.7350 \pm 0.1226}$ |
| **Representation Alignment** | Mean Cosine Similarity $\text{sim}(f_\theta(G_k), H_k)$ | N/A | $0.3443$ |
| *(Detached Symbiosis)* | Latent Waypoint Space Variance $\text{Var}(G_k)$ | N/A | $0.0077$ |
| **Temporal Granularity ($K$)** | Baseline (Matched 82M) | $27.53 \pm 0.25$ | N/A |
| *(WikiText-103 Val PPL)* | TGL ($K=4$) | N/A | $\mathbf{27.60 \pm 0.29}$ |
| | TGL ($K=8$) | N/A | $29.41 \pm 0.31$ |
| | TGL ($K=16$) | N/A | $29.42 \pm 0.33$ |
| **Forecasting Loss** | TGL (Full Symbiosis) | N/A | $29.41 \pm 0.31$ |
| *(WikiText-103 Val PPL)* | TGL (No Forecasting Loss) | N/A | $\mathbf{164.10 \pm 4.50}$ |
| **Trajectory Corruptions** | NORMAL (Unaltered $G$) | N/A | $\mathbf{27.56 \pm 0.32}$ |
| *(OpenWebText Val PPL)* | ZERO ($G_k \leftarrow 0$) | N/A | $50.03 \pm 1.20$ |
| | RANDOM ($G_k \leftarrow \mathcal{N}(0, 1)$) | N/A | $67.69 \pm 1.85$ |
| | SHUFFLE ($G_k \leftarrow G_{\text{rand}}$) | N/A | $\mathbf{103.56 \pm 2.40}$ |

---

### Human Evaluation Preferences

A blind pairwise A/B human study evaluating 30 generated completions across 3 independent annotators highlights the strengths of TGL:

* **Global Coherence**: Preferred TGL completions in **$68.0\%$** of cases (95% CI: $[53.4\%, 82.6\%]$; Fleiss' $\kappa = 0.72$, representing substantial agreement).
* **Repetition Avoidance**: Preferred TGL completions in **$74.0\%$** of cases (95% CI: $[60.2\%, 87.8\%]$; $\kappa = 0.78$).
* **Local Fluency**: Preferred the Baseline in **$54.0\%$** of cases (95% CI: $[38.5\%, 69.5\%]$; $\kappa = 0.65$).

*TGL suppresses autoregressive repetition loops and narrative drift, whereas the larger baseline model slightly benefits local grammatical transitions due to its double depth.*

---

### Qualitative Waypoint Steering

Below is a qualitative breakdown of a waypoint intervention. We compare a standard generation (Prompt A + $G^A$) with an intervened generation where technology waypoints are swapped with medical study waypoints ($G^{A \leftarrow B}_{3:5}$) in mid-generation:

* **Original Generation (Prompt A + $G^A$)**:
  * *Text*: "In a surprising turn of events, the tech giant announced today that it will allow the public to view the action in real time... the event will be held in the same place as all Apple products... 3 4 5 5 6 8 9 10 11..." (Collapses into repetition).
* **Intervened Generation (Prompt A + $G^{A \leftarrow B}_{3:5}$)**:
  * *Text*: "In a surprising turn of events, the tech giant announced today that it will announce that it will be moving to a new 'community center' of its new headquarters in the United States. 'The community center will open to the public and be expanded to a full year after we begin work on Phase Two,' says Kevin Smith, CEO of Facebook..."
* **Reference Generation (Prompt B + $G^B$)**:
  * *Text*: "The latest medical study published in the journal reveals a promising new treatment for cancer... proguretics that include a compound called zestrone-2..."

*The intervened generator does not spit out literal, out-of-context medical words (e.g., zestrone-2) which would break local syntax. Instead, it performs **thematic synthesis**, translating the structure of the medical plan (executive quotes, phase expansions) into a tech corporate expansion narrative.*

---

## 📊 Visualizations & Plots

The following plots validate TGL's architecture and performance (available under the `plots/` directory):

### 1. Validation Pareto Frontier
Maps validation perplexity vs. active KV Cache footprint at $N=512$. It shows TGL occupying the optimal trade-off frontier.
![Pareto Frontier](plots/pareto_frontier.png)

### 2. Repetition & Narrative Decay Curves
Tracks the duplicate 4-gram ratio as sequence length scales from 50 to 200 tokens. TGL maintains stable, low repetition rates, whereas the baseline exhibits rapid decay.
![Repetition Trends](plots/repetition_coherence_trends.png)

### 3. Layer-Wise Modulation Strength
Demonstrates the split modulation design. Layer normalization adjustments (FiLM parameters) remain zero through layers 1--6 (syntactic processing zone) and peak at deeper layers.
![FiLM Intensity](paper/Figures/film_intensity.png)

### 4. Perplexity vs. Context Length Sensitivity
Compares baseline and TGL validation perplexity as context prompt length increases. Highlights TGL's ability to compress longer context inputs.
![Prompt Sensitivity](paper/Figures/prompt_sensitivity.png)

### 5. Training Loss Profiles
Plots the convergence breakdown of the combined objective function, showing joint convergence of cross-entropy, InfoNCE forecasting, and chunk boundary losses.
![TGL Loss Breakdown](plots/tgl_loss_breakdown.png)

---

## 📝 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.