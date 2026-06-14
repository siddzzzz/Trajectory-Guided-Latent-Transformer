# Trajectory-Guided Latent Transformer (TGL)

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Python](https://img.shields.io/badge/python-3.8+-blue.svg?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)

Official PyTorch implementation of the **Trajectory-Guided Latent Transformer (TGL)**. This repository provides a robust, research-grade framework for training language models that plan their generation using continuous latent trajectories.

## 📖 Abstract

Standard autoregressive Transformers generate text token-by-token, heavily relying on local syntactic context. The **Trajectory-Guided Latent Transformer (TGL)** introduces a top-down planning mechanism. Given a prompt, a **Latent Planner** generates a sequence of $K$ continuous latent waypoints. A **Generator Decoder** then uses Feature-wise Linear Modulation (FiLM) layers to condition its token-by-token generation on an interpolated, smooth trajectory drawn from these waypoints. 

To ensure the waypoints capture meaningful semantic futures, TGL employs an **Exponential Moving Average (EMA) Target Network** to compute an InfoNCE-based contrastive forecasting loss, predicting future representations in latent space without teacher-forcing collapse.

## 🏗️ Architecture

The model consists of three primary components:
1. **Latent Planner**: A non-causal encoder and causal decoder that reads the prompt embeddings and outputs $K$ latent waypoints ($G$).
2. **Generator Decoder**: The main autoregressive engine. It applies FiLM modulations dynamically across its layers, shifting and scaling the residual stream based on the interpolated trajectory sequence ($g_{seq}$).
3. **EMA Target Network**: A momentum-updated copy of the Generator used to extract stable target representations ($h_{chunk}$) for the contrastive forecasting loss.

The total objective function is a weighted sum of:
* Autoregressive Cross-Entropy Loss ($\mathcal{L}_{text}$)
* InfoNCE Forecasting Loss ($\mathcal{L}_{fore}$)
* Chunk Boundary Prediction Loss ($\mathcal{L}_{bound}$)

## 📂 Repository Structure

```text
Trajectory-Guided-Latent-Transformer/
│
├── models/
│   ├── tgl_transformer.py   # Core TGL architecture (Planner, Generator, EMA, FiLM)
│   ├── baseline.py          # Standard GPT-2 style causal language model baseline
│   └── __init__.py
│
├── dataset.py               # HuggingFace datasets integration & tokenization
├── train.py                 # Resilient distributed training loop
├── create_zip.py            # Utility for packaging code for remote servers/GCP
└── README.md
```

## ⚙️ Installation & Requirements

Ensure you have Python 3.8+ and a CUDA-capable GPU (Ampere/Hopper architecture like L4/A100 recommended for BF16 support).

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets tqdm
```

## 🚀 Training

The `train.py` script is heavily optimized for large-scale sustained training runs. It features:
* **BF16 Mixed Precision**: Native support for `bfloat16` to prevent FP16 overflow spikes.
* **Resilient Resumption**: A custom `ResumableRandomSampler` that can instantaneously fast-forward to the exact batch if a run is interrupted.
* **EMA Stability**: Zero-initialized FiLM modulations to ensure stable training starts.

### Quick Start (Local Testing)
To verify the environment, run a fast test on the Shakespeare dataset:

```bash
python train.py --model_type tgl --dataset shakespeare --epochs 5 --batch_size 16 --restart_fresh
```

### Full-Scale Training (e.g., OpenWebText-10)
For training a `~350M` parameter model (GPT-2 Medium scale) on a large dataset like OpenWebText, use a safe learning rate (`1.5e-4` or `2e-4`) to account for gradient noise:

```bash
python train.py --model_type tgl \
    --dataset openwebtext-10 \
    --epochs 1 \
    --batch_size 16 \
    --accumulate_steps 16 \
    --lr 2e-4 \
    --max_seq_len 256 \
    --d_model 1024 \
    --num_heads 16 \
    --d_ff 4096 \
    --num_layers 12 \
    --K 8 \
    --precision bf16 \
    --checkpoint_dir checkpoints/openwebtext/tgl_gpt2medium_12L \
    --metrics_file metrics_tgl_gpt2medium_12L.json
```

### 🛑 Resuming from Checkpoints
If your instance restarts or fails, simply run the **exact same command** (without `--restart_fresh`). The script will automatically:
1. Locate the `latest_checkpoint_tgl.pt`.
2. Restore model, optimizer, and scaler states.
3. Use the `ResumableRandomSampler` to skip past the already processed data.
4. Catch-up the Cosine Learning Rate Scheduler to the exact correct step.

*(Note: If you need to manually override the learning rate upon resumption, `train.py` supports parsing the updated `--lr` flag directly).*

## 📊 Hyperparameter Guidelines

* **Learning Rate (`--lr`)**: 
  * `5e-4` is suitable for small datasets (WikiText-2, Shakespeare) with short training horizons.
  * `1e-4` to `2e-4` is strictly required for large datasets (OpenWebText) to prevent FiLM layer divergence over sustained periods.
* **Precision (`--precision`)**: Always prefer `bf16` if running on Ampere+ GPUs (like NVIDIA L4) to avoid 65,504 FP16 overflow spikes during the warmup phase.
* **Trajectory Waypoints (`--K`)**: Default is 8. Adjusting $K$ changes the granularity of the trajectory planning.

## 📝 License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.