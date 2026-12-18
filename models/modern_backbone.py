import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        out = (x_fp32 * inv_rms).to(orig_dtype)
        return out * self.weight


def fused_rmsnorm_film(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    gamma_film: torch.Tensor,
    beta_film: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Single-pass fused RMSNorm + FiLM modulation.

    Mathematically equivalent to:
        RMSNorm(x) * (1 + gamma_film) + beta_film
    with gamma_fused = norm_weight * (1 + gamma_film).
    """
    orig_dtype = x.dtype
    x_fp32 = x.float()
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + eps)
    normed = (x_fp32 * inv_rms).to(orig_dtype)
    fused_gamma = norm_weight * (1.0 + gamma_film)
    return normed * fused_gamma + beta_film


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) with dynamic sequence extension."""

    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.head_dim = head_dim
        self.max_seq_len_cached = 0
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._set_cos_sin_cache(max_seq_len, device=inv_freq.device, dtype=torch.float32)

    def _set_cos_sin_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos().to(dtype)
        self.sin_cached = emb.sin().to(dtype)

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        past_len: int = 0,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        needed = (int(position_ids.max().item()) + 1) if position_ids is not None else (past_len + seq_len)
        if needed > self.max_seq_len_cached or self.cos_cached.device != device or self.cos_cached.dtype != dtype:
            self._set_cos_sin_cache(max(needed, self.max_seq_len_cached), device=device, dtype=dtype)

        if position_ids is not None:
            # position_ids: (B, T) -> (B, 1, T, head_dim)
            cos = self.cos_cached[position_ids].unsqueeze(1)
            sin = self.sin_cached[position_ids].unsqueeze(1)
            return cos, sin

        cos = self.cos_cached[past_len : past_len + seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[past_len : past_len + seq_len].unsqueeze(0).unsqueeze(0)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Applies RoPE to query and key tensors of shape (B, H, T, D)."""
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network (Shazeer, 2020)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class CausalSelfAttentionKV(nn.Module):
    """Multi-Head / Grouped-Query Causal Self-Attention with RoPE, SDPA, and KV-Cache."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        assert num_heads % self.num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
        self.num_kv_groups = num_heads // self.num_kv_heads
        self.head_dim = d_model // num_heads
        self.dropout_p = dropout

        self.W_Q = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.W_K = nn.Linear(d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.W_V = nn.Linear(d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        is_causal: bool = True,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T_q, _ = x.shape
        q = self.W_Q(x).view(B, T_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_K(x).view(B, T_q, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.W_V(x).view(B, T_q, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            past_len = past_k.size(2)
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
        else:
            past_len = 0

        present_kv = (k, v) if use_cache else None

        if self.num_kv_groups > 1:
            k_attn = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_attn = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_attn, v_attn = k, v

        drop_p = self.dropout_p if self.training else 0.0
        T_k = k_attn.size(2)

        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
        elif not is_causal:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=None, dropout_p=drop_p, is_causal=False)
        elif past_len == 0:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=None, dropout_p=drop_p, is_causal=True)
        elif T_q == 1:
            # Single newly decoded token attends to all cached keys + itself
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=None, dropout_p=drop_p, is_causal=False)
        else:
            # Chunked prefill with cache: allow attending to all past tokens + causal within new chunk
            q_pos = torch.arange(past_len, past_len + T_q, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, T_k, device=x.device).unsqueeze(0)
            causal_chunk_mask = k_pos <= q_pos  # bool (T_q, T_k), True = attend
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=causal_chunk_mask, dropout_p=drop_p, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(B, T_q, self.d_model)
        return self.proj_dropout(self.out_proj(out)), present_kv


class ModernDecoderBlock(nn.Module):
    """Pre-RMSNorm + RoPE + SwiGLU Decoder Block with optional fused FiLM modulation."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        use_film: bool = False,
    ):
        super().__init__()
        self.use_film = use_film
        self.attn = CausalSelfAttentionKV(d_model, num_heads, num_kv_heads=num_kv_heads, dropout=dropout)
        self.ff = SwiGLU(d_model, d_ff, dropout=dropout)
        self.rms_1 = RMSNorm(d_model)
        self.rms_2 = RMSNorm(d_model)

        if use_film:
            self.film_1 = nn.Linear(d_model, 2 * d_model)
            self.film_2 = nn.Linear(d_model, 2 * d_model)
            self.film_gate_1 = nn.Linear(d_model, 1)
            self.film_gate_2 = nn.Linear(d_model, 1)
            nn.init.zeros_(self.film_1.weight)
            nn.init.zeros_(self.film_1.bias)
            nn.init.zeros_(self.film_2.weight)
            nn.init.zeros_(self.film_2.bias)
            nn.init.zeros_(self.film_gate_1.weight)
            nn.init.zeros_(self.film_gate_1.bias)
            nn.init.zeros_(self.film_gate_2.weight)
            nn.init.zeros_(self.film_gate_2.bias)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        g_seq: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        if self.use_film and g_seq is not None:
            gate_1 = torch.sigmoid(self.film_gate_1(x))
            gamma_1, beta_1 = self.film_1(g_seq).chunk(2, dim=-1)
            x_norm_1 = fused_rmsnorm_film(
                x, self.rms_1.weight, gate_1 * gamma_1, gate_1 * beta_1, eps=self.rms_1.eps
            )
            attn_out, present_kv = self.attn(
                x_norm_1, cos, sin, past_kv=past_kv, use_cache=use_cache, is_causal=True, attn_mask=attn_mask
            )
            x = x + attn_out

            gate_2 = torch.sigmoid(self.film_gate_2(x))
            gamma_2, beta_2 = self.film_2(g_seq).chunk(2, dim=-1)
            x_norm_2 = fused_rmsnorm_film(
                x, self.rms_2.weight, gate_2 * gamma_2, gate_2 * beta_2, eps=self.rms_2.eps
            )
            x = x + self.ff(x_norm_2)
        else:
            attn_out, present_kv = self.attn(
                self.rms_1(x), cos, sin, past_kv=past_kv, use_cache=use_cache, is_causal=True, attn_mask=attn_mask
            )
            x = x + attn_out
            x = x + self.ff(self.rms_2(x))
        return x, present_kv


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    greedy: bool = False,
    rng_generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    if greedy or temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    scaled = logits / temperature
    if top_k is not None and top_k > 0:
        v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
        scaled = scaled.masked_fill(scaled < v[:, [-1]], float("-inf"))
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=rng_generator)


class ModernBaselineLM(nn.Module):
    """Llama-style autoregressive Transformer (RoPE + RMSNorm + SwiGLU + FlashAttn/SDPA + KV-Cache)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        max_seq_len: int = 2048,
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.head_dim = d_model // num_heads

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
                    use_film=False,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.token_embed.weight = self.lm_head.weight

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("out_proj.weight") or pn.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * max(1, num_layers)))

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def kv_cache_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * dtype_bytes

    def forward_with_cache(
        self,
        idx: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = True,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]], torch.Tensor]:
        B, T = idx.shape
        past_len = past_key_values[0][0].size(2) if (past_key_values is not None and past_key_values[0] is not None) else 0
        x = self.embed_dropout(self.token_embed(idx))
        cos, sin = self.rope(T, device=x.device, dtype=x.dtype, past_len=past_len)

        present_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values is not None else None
            x, pkv = layer(x, cos, sin, g_seq=None, past_kv=past_kv, use_cache=use_cache)
            if use_cache and present_kvs is not None and pkv is not None:
                present_kvs.append(pkv)

        hidden = self.norm_f(x)
        logits = self.lm_head(hidden)
        return logits, present_kvs, hidden

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        logits, _, _ = self.forward_with_cache(idx, past_key_values=None, use_cache=False)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        greedy: bool = False,
        rng_generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        self.eval()
        device = next(self.parameters()).device
        idx = prompt_tokens.clone().to(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        logits, past_kvs, _ = self.forward_with_cache(idx, past_key_values=None, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        next_token = _sample_next_token(
            logits[:, -1, :], temperature=temperature, top_k=top_k, greedy=greedy, rng_generator=rng_generator
        )
        idx = torch.cat((idx, next_token), dim=1)

        if max_new_tokens <= 1:
            peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            return idx, {
                "prefill_ms": prefill_ms,
                "decode_ms": 0.0,
                "tokens_per_sec": 0.0,
                "peak_vram_gb": peak_vram,
            }

        t_dec0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            logits, past_kvs, _ = self.forward_with_cache(next_token, past_key_values=past_kvs, use_cache=True)
            next_token = _sample_next_token(
                logits[:, -1, :], temperature=temperature, top_k=top_k, greedy=greedy, rng_generator=rng_generator
            )
            idx = torch.cat((idx, next_token), dim=1)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        tok_per_sec = ((max_new_tokens - 1) / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0

        return idx, {
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "tokens_per_sec": tok_per_sec,
            "peak_vram_gb": peak_vram,
        }


# Controlled architectural presets for ICML experiments:
# - 24L_standard: Deep parameter baseline (~355M params, 100% KV-cache)
# - 12L_standard: Depth & KV-matched baseline (~203M params, 50% KV-cache)
# - 12L_wide_ffn: BOTH parameter-matched (~345M params) AND KV-cache-matched (50% KV-cache)
# - 12L_tgl:      12L Generator + 3L Planner (~320M active params, 50% generator KV-cache)
# - 82M_ablation_*: Fast WikiText-103 ablation configs
MODERN_PRESETS: Dict[str, Dict] = {
    "24L_standard": {
        "model_type": "baseline_modern",
        "d_model": 1024,
        "num_heads": 16,
        "num_kv_heads": 16,
        "d_ff": 2752,
        "num_layers": 24,
        "max_seq_len": 1024,
    },
    "12L_standard": {
        "model_type": "baseline_modern",
        "d_model": 1024,
        "num_heads": 16,
        "num_kv_heads": 16,
        "d_ff": 2752,
        "num_layers": 12,
        "max_seq_len": 1024,
    },
    "12L_wide_ffn": {
        "model_type": "baseline_modern",
        "d_model": 1024,
        "num_heads": 16,
        "num_kv_heads": 16,
        "d_ff": 5952,
        "num_layers": 12,
        "max_seq_len": 1024,
    },
    "12L_tgl": {
        "model_type": "tgl_modern",
        "d_model": 1024,
        "num_heads": 16,
        "num_kv_heads": 16,
        "d_ff": 2752,
        "num_layers": 12,
        "planner_layers": 3,
        "K": 8,
        "max_seq_len": 1024,
    },
    "82M_ablation_base": {
        "model_type": "baseline_modern",
        "d_model": 512,
        "num_heads": 8,
        "num_kv_heads": 8,
        "d_ff": 1408,
        "num_layers": 16,
        "max_seq_len": 512,
    },
    "82M_ablation_tgl": {
        "model_type": "tgl_modern",
        "d_model": 512,
        "num_heads": 8,
        "num_kv_heads": 8,
        "d_ff": 1408,
        "num_layers": 8,
        "planner_layers": 3,
        "K": 8,
        "max_seq_len": 512,
    },
    # Colab Pro Tier (~190M active params, fast fits within 100 CU / monthly Pro quota)
    "colab_24L_standard": {
        "model_type": "baseline_modern",
        "d_model": 768,
        "num_heads": 12,
        "num_kv_heads": 12,
        "d_ff": 2048,
        "num_layers": 24,
        "max_seq_len": 1024,
    },
    "colab_12L_standard": {
        "model_type": "baseline_modern",
        "d_model": 768,
        "num_heads": 12,
        "num_kv_heads": 12,
        "d_ff": 2048,
        "num_layers": 12,
        "max_seq_len": 1024,
    },
    "colab_12L_wide_ffn": {
        "model_type": "baseline_modern",
        "d_model": 768,
        "num_heads": 12,
        "num_kv_heads": 12,
        "d_ff": 4416,
        "num_layers": 12,
        "max_seq_len": 1024,
    },
    "colab_12L_tgl": {
        "model_type": "tgl_modern",
        "d_model": 768,
        "num_heads": 12,
        "num_kv_heads": 12,
        "d_ff": 2048,
        "num_layers": 12,
        "planner_layers": 3,
        "K": 8,
        "max_seq_len": 1024,
    },
}
