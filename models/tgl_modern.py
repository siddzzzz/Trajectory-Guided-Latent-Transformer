import copy
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modern_backbone import (
    CausalSelfAttentionKV,
    ModernDecoderBlock,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    _sample_next_token,
    apply_rotary_pos_emb,
)


def _sinusoidal_pe(K: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Computes fixed sinusoidal positional embeddings PE(k) for k in [0, K-1]."""
    position = torch.arange(K, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(K, d_model, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
    return pe.to(dtype)


class ModernEncoderBlock(nn.Module):
    """Bidirectional Pre-RMSNorm + RoPE + SwiGLU block for prompt encoding."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.rms_1 = RMSNorm(d_model)
        self.attn = CausalSelfAttentionKV(d_model, num_heads, num_kv_heads=num_heads, dropout=dropout)
        self.rms_2 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(self.rms_1(x), cos, sin, past_kv=None, use_cache=False, is_causal=False)
        x = x + attn_out
        x = x + self.ff(self.rms_2(x))
        return x


class CrossAttention(nn.Module):
    """Multi-head cross-attention from waypoint queries to prompt memory."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout_p = dropout

        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(self, q_in: torch.Tensor, kv_mem: torch.Tensor) -> torch.Tensor:
        B, K_len, _ = q_in.shape
        M_len = kv_mem.size(1)
        q = self.W_Q(q_in).view(B, K_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_K(kv_mem).view(B, M_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_V(kv_mem).view(B, M_len, self.num_heads, self.head_dim).transpose(1, 2)
        drop_p = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, K_len, self.d_model)
        return self.proj_dropout(self.out_proj(out))


class ModernPlannerDecoderBlock(nn.Module):
    """Causal trajectory query decoder layer with RoPE self-attention and prompt cross-attention."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.rms_1 = RMSNorm(d_model)
        self.self_attn = CausalSelfAttentionKV(d_model, num_heads, num_kv_heads=num_heads, dropout=dropout)
        self.rms_2 = RMSNorm(d_model)
        self.cross_attn = CrossAttention(d_model, num_heads, dropout=dropout)
        self.rms_3 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
    ) -> torch.Tensor:
        self_out, _ = self.self_attn(self.rms_1(tgt), cos_k, sin_k, past_kv=None, use_cache=False, is_causal=True)
        tgt = tgt + self_out
        tgt = tgt + self.cross_attn(self.rms_2(tgt), memory)
        tgt = tgt + self.ff(self.rms_3(tgt))
        return tgt


class ModernLatentPlanner(nn.Module):
    """Bidirectional prompt encoder + causal trajectory decoder generating K continuous waypoints."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int = 3,
        K: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.K = K
        self.d_model = d_model
        head_dim = d_model // num_heads

        self.prompt_rope = RotaryEmbedding(head_dim, max_seq_len=2048)
        self.query_rope = RotaryEmbedding(head_dim, max_seq_len=max(128, K * 2))

        self.encoder_layers = nn.ModuleList(
            [ModernEncoderBlock(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.encoder_norm = RMSNorm(d_model)

        self.decoder_layers = nn.ModuleList(
            [ModernPlannerDecoderBlock(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.decoder_norm = RMSNorm(d_model)

        self.Q_traj = nn.Parameter(torch.randn(K, d_model) * 0.02)
        self.proj_out = nn.Linear(d_model, d_model)

    def forward(self, x_prompt_embed: torch.Tensor) -> torch.Tensor:
        """Encodes prompt embeddings bidirectionally and forecasts K waypoints (B, K, d_model)."""
        B, T_p, _ = x_prompt_embed.shape
        cos_p, sin_p = self.prompt_rope(T_p, device=x_prompt_embed.device, dtype=x_prompt_embed.dtype, past_len=0)

        memory = x_prompt_embed
        for layer in self.encoder_layers:
            memory = layer(memory, cos_p, sin_p)
        memory = self.encoder_norm(memory)

        pe_k = _sinusoidal_pe(self.K, self.d_model, device=x_prompt_embed.device, dtype=x_prompt_embed.dtype)
        tgt = (self.Q_traj + 0.1 * pe_k).unsqueeze(0).expand(B, -1, -1)
        cos_k, sin_k = self.query_rope(self.K, device=tgt.device, dtype=tgt.dtype, past_len=0)

        for layer in self.decoder_layers:
            tgt = layer(tgt, memory, cos_k, sin_k)
        z = self.decoder_norm(tgt)
        return F.layer_norm(self.proj_out(z), (self.d_model,))


class ModernGeneratorDecoder(nn.Module):
    """Shallow split-modulation generator: lower half unconditioned syntax, upper half FiLM-steered."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        max_seq_len: int = 2048,
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.head_dim = d_model // num_heads
        self.max_seq_len = max_seq_len
        self.split_idx = num_layers // 2

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max(max_seq_len, 4096))

        self.layers = nn.ModuleList(
            [
                ModernDecoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    num_kv_heads=self.num_kv_heads,
                    dropout=dropout,
                    use_film=(i >= self.split_idx),
                )
                for i in range(num_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.boundary_head = nn.Linear(d_model, 1)
        self.token_embed.weight = self.lm_head.weight

    def forward_lower(
        self,
        idx: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        T = idx.size(1)
        past_len = past_key_values[0][0].size(2) if (past_key_values is not None and past_key_values[0] is not None) else 0
        x = self.embed_dropout(self.token_embed(idx))
        cos, sin = self.rope(T, device=x.device, dtype=x.dtype, past_len=past_len)

        lower_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if use_cache else None
        for i in range(self.split_idx):
            past_kv = past_key_values[i] if past_key_values is not None else None
            x, pkv = self.layers[i](x, cos, sin, g_seq=None, past_kv=past_kv, use_cache=use_cache)
            if use_cache and lower_kvs is not None and pkv is not None:
                lower_kvs.append(pkv)
        return x, cos, sin, lower_kvs

    def forward_upper(
        self,
        h_mid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        g_seq: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        x = h_mid
        upper_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if use_cache else None
        for i in range(self.split_idx, self.num_layers):
            past_kv = past_key_values[i] if past_key_values is not None else None
            g_arg = g_seq if self.layers[i].use_film else None
            x, pkv = self.layers[i](x, cos, sin, g_seq=g_arg, past_kv=past_kv, use_cache=use_cache, attn_mask=attn_mask)
            if use_cache and upper_kvs is not None and pkv is not None:
                upper_kvs.append(pkv)
        return self.norm_f(x), upper_kvs

    def forward_with_cache(
        self,
        idx: torch.Tensor,
        g_seq: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]], torch.Tensor]:
        h_mid, cos, sin, lower_kvs = self.forward_lower(idx, past_key_values=past_key_values, use_cache=use_cache)
        hidden, upper_kvs = self.forward_upper(
            h_mid, cos, sin, g_seq=g_seq, past_key_values=past_key_values, use_cache=use_cache
        )
        logits = self.lm_head(hidden)
        boundary_logits = self.boundary_head(hidden).squeeze(-1)
        present_kvs = (lower_kvs + upper_kvs) if (use_cache and lower_kvs is not None and upper_kvs is not None) else None
        return logits, boundary_logits, present_kvs, hidden

    def forward(
        self, idx: torch.Tensor, g_seq: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, boundary_logits, _, hidden = self.forward_with_cache(idx, g_seq=g_seq, past_key_values=None, use_cache=False)
        return logits, boundary_logits, hidden


class TGLModern(nn.Module):
    """Trajectory-Guided Latent Transformer with Modern Backbone & Unconditioned Detached Symbiosis.

    Supported `symbiosis_mode` variants for full 4-way optimization ablations:
        - 'uncond_sg': Target H_k comes from unconditioned upper layers (g_seq=None) under stop-gradient.
                       Eliminates FiLM leakage while retaining zero EMA VRAM overhead (Default).
        - 'cond_sg':   Legacy AAAI behavior: target H_k comes from detached conditioned states.
        - 'no_sg':     Target H_k comes from unconditioned upper layers WITH gradients active (ablation).
        - 'ema':       Target H_k comes from a separate EMA generator copy under torch.no_grad() (ablation).
        - 'none':      Disables contrastive forecasting loss (No-Forecasting ablation).
    """

    VALID_SYMBIOSIS_MODES = ("uncond_sg", "cond_sg", "no_sg", "ema", "none")

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        max_seq_len: int = 2048,
        K: int = 8,
        planner_layers: int = 3,
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.1,
        symbiosis_mode: str = "uncond_sg",
        temp: float = 0.07,
        prompt_attn_drop_p: float = 0.0,
        train_windows: int = 1,
    ):
        super().__init__()
        assert symbiosis_mode in self.VALID_SYMBIOSIS_MODES, f"Unknown symbiosis_mode: {symbiosis_mode}"
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.K = K
        self.planner_layers = planner_layers
        self.symbiosis_mode = symbiosis_mode
        self.temp = temp
        self.prompt_attn_drop_p = float(prompt_attn_drop_p)
        self.train_windows = max(1, int(train_windows))

        self.planner = ModernLatentPlanner(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=planner_layers,
            K=K,
            dropout=dropout,
        )
        self.generator = ModernGeneratorDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            num_kv_heads=self.num_kv_heads,
            dropout=dropout,
        )
        self.forecasting_head = nn.Linear(d_model, d_model, bias=False)

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("out_proj.weight") or pn.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * max(1, num_layers)))

        # Near-identity FiLM projections (small std breaks zero-gradient symmetry at Step 1; biases & gates start at 0)
        for m in self.generator.modules():
            if isinstance(m, ModernDecoderBlock) and m.use_film:
                nn.init.normal_(m.film_1.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.film_1.bias)
                nn.init.normal_(m.film_2.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.film_2.bias)
                nn.init.zeros_(m.film_gate_1.weight)
                nn.init.zeros_(m.film_gate_1.bias)
                nn.init.zeros_(m.film_gate_2.weight)
                nn.init.zeros_(m.film_gate_2.bias)

        if symbiosis_mode == "ema":
            self.generator_ema: Optional[ModernGeneratorDecoder] = copy.deepcopy(self.generator)
            for param in self.generator_ema.parameters():
                param.requires_grad = False
        else:
            self.generator_ema = None

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def update_ema(self, decay: float = 0.999):
        if self.generator_ema is None:
            return
        for p, p_ema in zip(self.generator.parameters(), self.generator_ema.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    def kv_cache_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        return 2 * self.num_layers * self.num_kv_heads * self.generator.head_dim * dtype_bytes

    def encode_prompt_waypoints(self, prompt_idx: torch.Tensor) -> torch.Tensor:
        """Runs only the Latent Planner on prompt token IDs without polluting generator gradients."""
        prompt_embeds = self.generator.token_embed(prompt_idx)
        return self.planner(prompt_embeds)

    @staticmethod
    def _build_window_specs(N: int, prompt_len: int, num_windows: int, K: int) -> List[Tuple[int, int, int, int]]:
        """Computes (prompt_start, prompt_end, cont_start, cont_end) tuples for single- or multi-window training."""
        if num_windows <= 1 or (N - prompt_len) < max(2 * K, 2):
            return [(0, prompt_len, prompt_len, N)]
        W = min(num_windows, max(1, (N - prompt_len) // max(K, 1)))
        if W <= 1:
            return [(0, prompt_len, prompt_len, N)]
        span = (N - prompt_len) // W
        specs: List[Tuple[int, int, int, int]] = []
        for w in range(W):
            c_start = prompt_len + w * span
            c_end = N if w == W - 1 else c_start + span
            p_end = c_start
            p_start = c_start - prompt_len
            specs.append((p_start, p_end, c_start, c_end))
        return specs

    @staticmethod
    def _build_prompt_drop_mask(
        B: int,
        N: int,
        window_specs: List[Tuple[int, int, int, int]],
        drop_p: float,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Builds upper-layer causal mask that drops direct prompt-token attention for a random subset of batch items."""
        if drop_p <= 0.0:
            return None
        drop_flags = torch.rand(B, device=device) < drop_p
        if not drop_flags.any():
            return None
        base = torch.tril(torch.ones((N, N), dtype=torch.bool, device=device))
        mask = base.unsqueeze(0).unsqueeze(0).expand(B, 1, N, N).clone()
        for p_start, p_end, c_start, c_end in window_specs:
            mask[drop_flags, :, c_start:c_end, p_start:p_end] = False
        return mask

    @staticmethod
    def _fill_window_trajectory(
        G_win: torch.Tensor,
        g_seq: torch.Tensor,
        boundary_targets: torch.Tensor,
        c_start: int,
        c_end: int,
    ) -> int:
        """Populates interpolated waypoint trajectory and boundary targets for [c_start, c_end)."""
        B, K, _ = G_win.shape
        device = G_win.device
        L_r = max(1, c_end - c_start)
        C = max(1, math.ceil(L_r / K))

        t_resp = torch.arange(c_end - c_start, device=device)
        if t_resp.numel() == 0:
            return C

        k_idx = torch.clamp(t_resp // C, max=K - 1)
        k_prev = torch.clamp(k_idx - 1, min=0)
        alpha = ((t_resp - k_idx * C).to(G_win.dtype) / float(C)).view(1, -1, 1)

        G_k = G_win[:, k_idx, :]
        G_prev = G_win[:, k_prev, :]
        is_first = (k_idx == 0).view(1, -1, 1)
        g_seq[:, c_start:c_end, :] = torch.where(is_first, G_k, (1.0 - alpha) * G_prev + alpha * G_k)

        is_bound = ((t_resp == (k_idx + 1) * C - 1) & (k_idx < K - 1)).to(G_win.dtype)
        boundary_targets[:, c_start:c_end] = is_bound.unsqueeze(0).expand(B, -1)
        return C

    @staticmethod
    def _build_training_trajectory(
        G: torch.Tensor,
        N: int,
        prompt_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Vectorized construction of g_seq (B, N, d_model) and boundary_targets (B, N)."""
        B, _, D = G.shape
        device = G.device
        g_seq = torch.zeros(B, N, D, device=device, dtype=G.dtype)
        boundary_targets = torch.full((B, N), -1.0, device=device, dtype=G.dtype)
        C = TGLModern._fill_window_trajectory(G, g_seq, boundary_targets, prompt_len, N)
        return g_seq, boundary_targets, C

    @staticmethod
    def _pool_chunk_states(hidden_seq: torch.Tensor, c_start: int, c_end: int, K: int, C: int) -> torch.Tensor:
        """Mean-pools generator representations across each temporal chunk k in [0, K-1] within [c_start, c_end)."""
        B, _, D = hidden_seq.shape
        h_chunks = hidden_seq.new_zeros(B, K, D)
        for k in range(K):
            start = c_start + k * C
            end = min(c_start + (k + 1) * C, c_end)
            if start < end:
                h_chunks[:, k, :] = hidden_seq[:, start:end, :].mean(dim=1)
        return h_chunks

    @staticmethod
    def _corrupt_waypoints(G: torch.Tensor, ablation_mode: Optional[str]) -> torch.Tensor:
        if ablation_mode is None:
            return G
        if ablation_mode == "zero":
            return torch.zeros_like(G)
        if ablation_mode == "random":
            return torch.randn_like(G) * (G.std() + 1e-6) + G.mean()
        if ablation_mode == "shuffle":
            B, K, _ = G.shape
            out = G.clone()
            for b in range(B):
                out[b] = out[b, torch.randperm(K, device=G.device), :]
            return out
        raise ValueError(f"Unsupported ablation_mode: {ablation_mode}")

    def forward(
        self,
        idx: torch.Tensor,
        prompt_len: int,
        targets: Optional[torch.Tensor] = None,
        ablation_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, N = idx.shape
        device = idx.device

        window_specs = self._build_window_specs(N, prompt_len, self.train_windows, self.K)
        W = len(window_specs)

        # Stack all window prompts along batch dim cleanly: (W, B, prompt_len) -> (W * B, prompt_len)
        prompt_ids_all = torch.cat([idx[:, p_s:p_e] for (p_s, p_e, _, _) in window_specs], dim=0)
        # Shield token_embed from planner gradients so generator parameters never optimize InfoNCE directly
        prompt_embeds = self.generator.token_embed(prompt_ids_all).detach()
        G_flat = self.planner(prompt_embeds)  # (W * B, K, D)
        G_all = G_flat.view(W, B, self.K, self.d_model).transpose(0, 1).contiguous()  # (B, W, K, D)

        G_used_all = self._corrupt_waypoints(G_all.reshape(B * W, self.K, self.d_model), ablation_mode).view(
            B, W, self.K, self.d_model
        )

        g_seq = torch.zeros(B, N, self.d_model, device=device, dtype=G_all.dtype)
        boundary_targets = torch.full((B, N), -1.0, device=device, dtype=G_all.dtype)
        chunk_sizes: List[int] = []
        for w, (_, _, c_start, c_end) in enumerate(window_specs):
            C_w = self._fill_window_trajectory(G_used_all[:, w, :, :], g_seq, boundary_targets, c_start, c_end)
            chunk_sizes.append(C_w)

        upper_attn_mask = (
            self._build_prompt_drop_mask(B, N, window_specs, self.prompt_attn_drop_p, device)
            if (self.training and self.prompt_attn_drop_p > 0.0 and ablation_mode is None)
            else None
        )

        # Split execution enables zero-leakage unconditioned targets from the exact same lower activations
        h_mid, cos, sin, _ = self.generator.forward_lower(idx, past_key_values=None, use_cache=False)
        hidden_cond, _ = self.generator.forward_upper(
            h_mid, cos, sin, g_seq=g_seq, past_key_values=None, use_cache=False, attn_mask=upper_attn_mask
        )
        logits = self.generator.lm_head(hidden_cond)
        boundary_logits = self.generator.boundary_head(hidden_cond).squeeze(-1)

        loss_text = None
        loss_forecasting = None
        loss_boundary = None

        if targets is not None:
            if self.training:
                loss_text = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-1,
                )
            else:
                start_idx = max(0, min(prompt_len - 1, logits.size(1) - 1))
                loss_text = F.cross_entropy(
                    logits[:, start_idx:, :].reshape(-1, logits.size(-1)),
                    targets[:, start_idx:].reshape(-1),
                    ignore_index=-1,
                )

            mask = boundary_targets != -1.0
            if mask.any():
                loss_boundary = F.binary_cross_entropy_with_logits(boundary_logits[mask], boundary_targets[mask])
            else:
                loss_boundary = logits.new_zeros(())

            if self.symbiosis_mode == "none":
                loss_forecasting = logits.new_zeros(())
            else:
                if self.symbiosis_mode == "uncond_sg":
                    with torch.no_grad():
                        h_target_seq, _ = self.generator.forward_upper(
                            h_mid.detach(), cos, sin, g_seq=None, past_key_values=None, use_cache=False, attn_mask=None
                        )
                elif self.symbiosis_mode == "cond_sg":
                    h_target_seq = hidden_cond.detach()
                elif self.symbiosis_mode == "no_sg":
                    # Gradients intentionally flow through h_mid -> lower & upper layers (anti-collapse ablation)
                    h_target_seq, _ = self.generator.forward_upper(
                        h_mid, cos, sin, g_seq=None, past_key_values=None, use_cache=False, attn_mask=None
                    )
                elif self.symbiosis_mode == "ema":
                    assert self.generator_ema is not None
                    with torch.no_grad():
                        _, _, _, h_target_seq = self.generator_ema.forward_with_cache(
                            idx, g_seq=None, past_key_values=None, use_cache=False
                        )
                else:
                    raise RuntimeError(f"Unhandled symbiosis_mode: {self.symbiosis_mode}")

                h_windows = torch.stack(
                    [
                        self._pool_chunk_states(h_target_seq, c_start=c_start, c_end=c_end, K=self.K, C=chunk_sizes[w])
                        for w, (_, _, c_start, c_end) in enumerate(window_specs)
                    ],
                    dim=1,
                )  # (B, W, K, D)

                G_win_f = G_all.reshape(B * W, self.K, self.d_model).float()
                h_win_f = h_windows.reshape(B * W, self.K, self.d_model).float()
                # Mean-center targets across batch and horizon to eliminate the anisotropic Transformer representation cone
                h_centered = h_win_f - h_win_f.mean(dim=(0, 1), keepdim=True)

                g_proj = self.forecasting_head(G_all.reshape(B * W, self.K, self.d_model))
                g_n = F.normalize(g_proj.float(), p=2, dim=-1)
                h_n = F.normalize(h_centered, p=2, dim=-1)

                sim_global = torch.matmul(
                    g_n.reshape(B * W * self.K, -1), h_n.reshape(B * W * self.K, -1).T
                ) / self.temp
                lbls_global = torch.arange(B * W * self.K, device=device)
                loss_global = F.cross_entropy(sim_global, lbls_global, reduction="mean")

                sim_temp = torch.bmm(g_n, h_n.transpose(1, 2)) / self.temp
                lbls_temp = torch.arange(self.K, device=device).unsqueeze(0).expand(B * W, -1)
                loss_temp = F.cross_entropy(
                    sim_temp.reshape(B * W * self.K, self.K), lbls_temp.reshape(B * W * self.K), reduction="mean"
                )

                # Explicit zero-mean centering and within-sequence temporal decorrelation directly on planner waypoints G
                loss_center = G_win_f.mean(dim=(0, 1)).pow(2).mean()
                g_raw_n = F.normalize(G_win_f, p=2, dim=-1)
                gram = torch.bmm(g_raw_n, g_raw_n.transpose(1, 2))
                eye_k = torch.eye(self.K, device=device, dtype=torch.bool).unsqueeze(0)
                loss_decor = gram.masked_select(~eye_k).pow(2).mean() if self.K > 1 else logits.new_zeros(())

                loss_forecasting = 0.5 * loss_global + 0.5 * loss_temp + 5.0 * loss_center + loss_decor

        return logits, G_all[:, 0, :, :], boundary_logits, loss_text, loss_forecasting, loss_boundary

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        greedy: bool = False,
        rng_generator: Optional[torch.Generator] = None,
        boundary_mode: str = "dynamic",
        chunk_size: int = 32,
        planner_ctx_len: int = 64,
        ablation_mode: Optional[str] = None,
        intervention_spec: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Open-ended KV-cached generation with sliding-window replanning and controlled interventions."""
        self.eval()
        device = next(self.parameters()).device
        idx = prompt_tokens.clone().to(device)
        B, prompt_len = idx.shape

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        # 1. Plan first waypoint window G^(0)
        t_plan0 = time.perf_counter()
        if intervention_spec is not None and "G_override" in intervention_spec:
            G_curr = intervention_spec["G_override"].to(device).clone()
        else:
            G_curr = self.encode_prompt_waypoints(idx)
        G_curr = self._corrupt_waypoints(G_curr, ablation_mode)

        if intervention_spec is not None and "G_target" in intervention_spec:
            swap_from = int(intervention_spec.get("swap_from_k", 0))
            swap_to = int(intervention_spec.get("swap_to_k", self.K))
            G_tgt = intervention_spec["G_target"].to(device)
            G_curr[:, swap_from:swap_to, :] = G_tgt[:, swap_from:swap_to, :]

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        first_plan_ms = (time.perf_counter() - t_plan0) * 1000.0
        planner_times_ms: List[float] = [first_plan_ms]

        # 2. Prefill prompt once through generator with KV-cache (prompt receives zero g_seq)
        t_pre0 = time.perf_counter()
        g_prompt = torch.zeros(B, prompt_len, self.d_model, device=device, dtype=G_curr.dtype)
        logits, _, past_kvs, _ = self.generator.forward_with_cache(idx, g_seq=g_prompt, past_key_values=None, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        active_k = torch.zeros(B, dtype=torch.long, device=device)
        accumulator = torch.zeros(B, device=device)
        tokens_in_chunk = torch.zeros(B, dtype=torch.long, device=device)
        window_boundaries: List[List[int]] = [[] for _ in range(B)]
        waypoint_history: List[List[int]] = [[] for _ in range(B)]

        next_token = _sample_next_token(
            logits[:, -1, :], temperature=temperature, top_k=top_k, greedy=greedy, rng_generator=rng_generator
        )
        idx = torch.cat((idx, next_token), dim=1)
        for b in range(B):
            waypoint_history[b].append(int(active_k[b].item()))

        batch_arange = torch.arange(B, device=device)
        t_dec0 = time.perf_counter()

        for step in range(1, max_new_tokens):
            g_step = G_curr[batch_arange, active_k, :].unsqueeze(1)
            logits, boundary_logits, past_kvs, _ = self.generator.forward_with_cache(
                next_token, g_seq=g_step, past_key_values=past_kvs, use_cache=True
            )

            next_token = _sample_next_token(
                logits[:, -1, :], temperature=temperature, top_k=top_k, greedy=greedy, rng_generator=rng_generator
            )
            idx = torch.cat((idx, next_token), dim=1)
            tokens_in_chunk += 1

            if boundary_mode == "fixed":
                advance_mask = tokens_in_chunk >= chunk_size
            else:
                p_trans = torch.sigmoid(boundary_logits[:, -1])
                accumulator = accumulator + p_trans
                advance_mask = (accumulator >= 1.0) | (tokens_in_chunk >= max(chunk_size * 2, 1))

            for b in range(B):
                waypoint_history[b].append(int(active_k[b].item()))
                if bool(advance_mask[b].item()):
                    active_k[b] += 1
                    tokens_in_chunk[b] = 0
                    if boundary_mode == "dynamic":
                        accumulator[b] = max(0.0, float(accumulator[b].item()) - 1.0)

                    # Sliding-window replanning trigger when current K waypoints are exhausted
                    if int(active_k[b].item()) >= self.K:
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        t_rp0 = time.perf_counter()
                        ctx_slice = idx[b : b + 1, -planner_ctx_len:]
                        G_new_b = self.encode_prompt_waypoints(ctx_slice)
                        G_new_b = self._corrupt_waypoints(G_new_b, ablation_mode)
                        G_curr[b : b + 1] = G_new_b
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        planner_times_ms.append((time.perf_counter() - t_rp0) * 1000.0)
                        active_k[b] = 0
                        accumulator[b] = 0.0
                        window_boundaries[b].append(prompt_len + step)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        total_planner_ms = sum(planner_times_ms)
        tok_per_sec = ((max_new_tokens - 1) / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0

        telemetry: Dict[str, Any] = {
            "num_planner_calls": len(planner_times_ms),
            "first_planner_ms": first_plan_ms,
            "planner_times_ms": planner_times_ms,
            "total_planner_ms": total_planner_ms,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "tokens_per_sec": tok_per_sec,
            "peak_vram_gb": peak_vram,
            "window_boundaries": window_boundaries,
            "waypoint_history": waypoint_history,
        }
        return idx, telemetry
