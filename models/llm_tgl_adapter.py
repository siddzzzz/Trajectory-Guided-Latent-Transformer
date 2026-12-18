import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modern_backbone import _sample_next_token
from .tgl_modern import ModernLatentPlanner


def _resolve_transformer_core(base_model: nn.Module):
    """Resolves (core, embed_tokens, decoder_layers, final_norm) across HF and PEFT-wrapped CausalLMs."""
    queue: List[nn.Module] = [base_model]
    visited = set()
    while queue:
        cur = queue.pop(0)
        if cur is None or id(cur) in visited:
            continue
        visited.add(id(cur))
        if hasattr(cur, "layers") and hasattr(cur, "embed_tokens"):
            return cur, cur.embed_tokens, cur.layers, getattr(cur, "norm", None)
        for attr in ("model", "base_model", "module"):
            nxt = getattr(cur, attr, None)
            if isinstance(nxt, nn.Module) and id(nxt) not in visited:
                queue.append(nxt)
    raise ValueError(
        "Unsupported CausalLM structure. Expected attributes `model.embed_tokens` and `model.layers`."
    )


class PretrainedLLMTGLAdapter(nn.Module):
    """Attaches a single-pass Latent Planner + zero-initialized FiLM modulators to a pretrained CausalLM.

    Supports depth-pruning (`keep_layers`, e.g., keeping 14/28 layers of Qwen2.5-1.5B for 50% KV-cache)
    and trains via Unconditioned Detached Symbiosis + KV-cached sliding-window generation.
    """

    def __init__(
        self,
        base_model_name: str = "Qwen/Qwen2.5-1.5B",
        K: int = 8,
        planner_layers: int = 2,
        keep_layers: Optional[int] = None,
        freeze_backbone: bool = True,
        use_lora: bool = False,
        lora_r: int = 16,
        dropout: float = 0.1,
        temp: float = 0.07,
        disable_tgl: bool = False,
        base_model_override: Optional[nn.Module] = None,
        torch_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.base_model_name = base_model_name
        self.K = K
        self.planner_layers = planner_layers
        self.temp = temp
        self.disable_tgl = disable_tgl

        if base_model_override is not None:
            self.backbone = base_model_override
        else:
            from transformers import AutoModelForCausalLM

            load_kwargs: Dict[str, Any] = {}
            if torch_dtype is not None:
                load_kwargs["torch_dtype"] = torch_dtype
            self.backbone = AutoModelForCausalLM.from_pretrained(base_model_name, **load_kwargs)

        core, self.embed_tokens, layers, _ = _resolve_transformer_core(self.backbone)
        total_orig_layers = len(layers)
        if keep_layers is not None and keep_layers < total_orig_layers:
            core.layers = nn.ModuleList(list(layers)[:keep_layers])
            if hasattr(self.backbone.config, "num_hidden_layers"):
                self.backbone.config.num_hidden_layers = keep_layers
            for idx_l, layer in enumerate(core.layers):
                attn = getattr(layer, "self_attn", None)
                if attn is not None and hasattr(attn, "layer_idx"):
                    attn.layer_idx = idx_l

        self.layers = core.layers
        self.num_layers = len(self.layers)
        self.split_idx = self.num_layers // 2

        cfg = self.backbone.config
        self.d_model = int(cfg.hidden_size)
        num_heads = int(cfg.num_attention_heads)
        d_ff = int(getattr(cfg, "intermediate_size", 4 * self.d_model))
        planner_heads = min(num_heads, max(1, self.d_model // 64))
        while self.d_model % planner_heads != 0 and planner_heads > 1:
            planner_heads -= 1
        planner_ff = min(d_ff, 2 * self.d_model)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        if use_lora:
            from peft import LoraConfig, TaskType, get_peft_model

            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_r,
                lora_alpha=2 * lora_r,
                lora_dropout=dropout,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            )
            self.backbone = get_peft_model(self.backbone, lora_cfg)
            if hasattr(self.backbone, "enable_input_require_grads"):
                self.backbone.enable_input_require_grads()
            core, self.embed_tokens, self.layers, _ = _resolve_transformer_core(self.backbone)

        self._active_g_seq: Optional[torch.Tensor] = None
        self._hook_handles: List[Any] = []
        if not self.disable_tgl:
            self.planner = ModernLatentPlanner(
                d_model=self.d_model,
                num_heads=planner_heads,
                d_ff=planner_ff,
                num_layers=planner_layers,
                K=K,
                dropout=dropout,
            )
            self.forecasting_head = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
            self.boundary_head = nn.Linear(self.d_model, 1)

            # Zero-initialized FiLM modulators for upper half of active LLM layers
            num_modulated = self.num_layers - self.split_idx
            self.film_attn = nn.ModuleList([nn.Linear(self.d_model, 2 * self.d_model) for _ in range(num_modulated)])
            self.film_ffn = nn.ModuleList([nn.Linear(self.d_model, 2 * self.d_model) for _ in range(num_modulated)])
            for m in list(self.film_attn) + list(self.film_ffn):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

            self._register_film_hooks()

    def _register_film_hooks(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

        for mod_idx, layer_idx in enumerate(range(self.split_idx, self.num_layers)):
            layer = self.layers[layer_idx]
            ln_1 = getattr(layer, "input_layernorm", None)
            ln_2 = getattr(layer, "post_attention_layernorm", None)

            if ln_1 is not None:
                def _make_hook(proj_module: nn.Module):
                    def _hook(_mod, _inp, out):
                        if self._active_g_seq is None:
                            return out
                        g = self._active_g_seq
                        if g.size(1) != out.size(1):
                            g = g[:, -out.size(1) :, :]
                        w_dtype = next(proj_module.parameters()).dtype
                        g = g.to(device=out.device, dtype=w_dtype)
                        gamma, beta = proj_module(g).chunk(2, dim=-1)
                        return out * (1.0 + gamma.to(out.dtype)) + beta.to(out.dtype)
                    return _hook

                self._hook_handles.append(ln_1.register_forward_hook(_make_hook(self.film_attn[mod_idx])))
            if ln_2 is not None:
                def _make_hook_ffn(proj_module: nn.Module):
                    def _hook(_mod, _inp, out):
                        if self._active_g_seq is None:
                            return out
                        g = self._active_g_seq
                        if g.size(1) != out.size(1):
                            g = g[:, -out.size(1) :, :]
                        w_dtype = next(proj_module.parameters()).dtype
                        g = g.to(device=out.device, dtype=w_dtype)
                        gamma, beta = proj_module(g).chunk(2, dim=-1)
                        return out * (1.0 + gamma.to(out.dtype)) + beta.to(out.dtype)
                    return _hook

                self._hook_handles.append(ln_2.register_forward_hook(_make_hook_ffn(self.film_ffn[mod_idx])))

    def encode_prompt_waypoints(self, prompt_idx: torch.Tensor) -> torch.Tensor:
        embed_dtype = next(self.planner.parameters()).dtype
        prompt_embeds = self.embed_tokens(prompt_idx).detach().to(embed_dtype)
        return self.planner(prompt_embeds)

    @staticmethod
    def _build_trajectory(G: torch.Tensor, N: int, prompt_len: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        B, K, D = G.shape
        device = G.device
        L_r = max(1, N - prompt_len)
        C = max(1, math.ceil(L_r / K))

        g_seq = torch.zeros(B, N, D, device=device, dtype=G.dtype)
        boundary_targets = torch.full((B, N), -1.0, device=device, dtype=G.dtype)

        t_resp = torch.arange(N - prompt_len, device=device)
        if t_resp.numel() == 0:
            return g_seq, boundary_targets, C

        k_idx = torch.clamp(t_resp // C, max=K - 1)
        k_prev = torch.clamp(k_idx - 1, min=0)
        alpha = ((t_resp - k_idx * C).to(G.dtype) / float(C)).view(1, -1, 1)

        G_k = G[:, k_idx, :]
        G_prev = G[:, k_prev, :]
        is_first = (k_idx == 0).view(1, -1, 1)
        g_seq[:, prompt_len:, :] = torch.where(is_first, G_k, (1.0 - alpha) * G_prev + alpha * G_k)

        is_bound = ((t_resp == (k_idx + 1) * C - 1) & (k_idx < K - 1)).to(G.dtype)
        boundary_targets[:, prompt_len:] = is_bound.unsqueeze(0).expand(B, -1)
        return g_seq, boundary_targets, C

    def forward(
        self,
        idx: torch.Tensor,
        prompt_len: int,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, N = idx.shape
        if self.disable_tgl:
            outputs = self.backbone(input_ids=idx, use_cache=False)
            logits = outputs.logits
            loss_text = None
            loss_forecasting = None
            loss_boundary = None
            if targets is not None:
                start_idx = max(0, min(prompt_len - 1, logits.size(1) - 1))
                loss_text = F.cross_entropy(
                    logits[:, start_idx:, :].reshape(-1, logits.size(-1)),
                    targets[:, start_idx:].reshape(-1),
                    ignore_index=-1,
                )
                loss_forecasting = logits.new_zeros(())
                loss_boundary = logits.new_zeros(())
            dummy_G = logits.new_zeros((B, self.K, self.d_model))
            dummy_b = logits.new_zeros((B, N))
            return logits, dummy_G, dummy_b, loss_text, loss_forecasting, loss_boundary

        G = self.encode_prompt_waypoints(idx[:, :prompt_len])
        g_seq, boundary_targets, C = self._build_trajectory(G, N=N, prompt_len=prompt_len)

        self._active_g_seq = g_seq
        try:
            outputs = self.backbone(input_ids=idx, use_cache=False, output_hidden_states=True)
        finally:
            self._active_g_seq = None

        logits = outputs.logits
        hidden_cond = outputs.hidden_states[-1]
        b_dtype = self.boundary_head.weight.dtype
        boundary_logits = self.boundary_head(hidden_cond.to(b_dtype)).squeeze(-1)

        loss_text = None
        loss_forecasting = None
        loss_boundary = None

        if targets is not None:
            loss_text = F.cross_entropy(
                logits[:, prompt_len - 1 :, :].reshape(-1, logits.size(-1)),
                targets[:, prompt_len - 1 :].reshape(-1),
                ignore_index=-1,
            )
            mask = boundary_targets != -1.0
            if mask.any():
                loss_boundary = F.binary_cross_entropy_with_logits(
                    boundary_logits[mask], boundary_targets[mask].to(boundary_logits.dtype)
                )
            else:
                loss_boundary = logits.new_zeros(())

            # Unconditioned Detached Symbiosis targets: FiLM disabled under torch.no_grad()
            with torch.no_grad():
                self._active_g_seq = None
                uncond_out = self.backbone(input_ids=idx, use_cache=False, output_hidden_states=True)
                h_uncond = uncond_out.hidden_states[-1]

            h_chunks = hidden_cond.new_zeros(B, self.K, self.d_model, dtype=G.dtype)
            for k in range(self.K):
                start = prompt_len + k * C
                end = min(prompt_len + (k + 1) * C, N)
                if start < end:
                    h_chunks[:, k, :] = h_uncond[:, start:end, :].mean(dim=1).to(G.dtype)

            h_chunks_f = h_chunks.float()
            h_centered = h_chunks_f - h_chunks_f.mean(dim=(0, 1), keepdim=True)
            G_f = G.float()

            g_proj = self.forecasting_head(G)
            g_n = F.normalize(g_proj.float(), p=2, dim=-1)
            h_n = F.normalize(h_centered, p=2, dim=-1)
            sim_global = torch.matmul(g_n.reshape(B * self.K, -1), h_n.reshape(B * self.K, -1).T) / self.temp
            lbls_global = torch.arange(B * self.K, device=idx.device)
            loss_global = F.cross_entropy(sim_global, lbls_global, reduction="mean")

            sim_temp = torch.bmm(g_n, h_n.transpose(1, 2)) / self.temp
            lbls_temp = torch.arange(self.K, device=idx.device).unsqueeze(0).expand(B, -1)
            loss_temp = F.cross_entropy(sim_temp.reshape(B * self.K, self.K), lbls_temp.reshape(B * self.K), reduction="mean")

            loss_center = G_f.mean(dim=(0, 1)).pow(2).mean()
            g_raw_n = F.normalize(G_f, p=2, dim=-1)
            gram = torch.bmm(g_raw_n, g_raw_n.transpose(1, 2))
            eye_k = torch.eye(self.K, device=idx.device, dtype=torch.bool).unsqueeze(0)
            loss_decor = gram.masked_select(~eye_k).pow(2).mean() if self.K > 1 else logits.new_zeros(())

            loss_forecasting = 0.5 * loss_global + 0.5 * loss_temp + loss_center + loss_decor

        return logits, G, boundary_logits, loss_text, loss_forecasting, loss_boundary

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
        intervention_spec: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        self.eval()
        device = next(self.planner.parameters()).device
        idx = prompt_tokens.clone().to(device)
        B, prompt_len = idx.shape

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        t_plan0 = time.perf_counter()
        G_curr = self.encode_prompt_waypoints(idx)
        if intervention_spec is not None and "G_target" in intervention_spec:
            swap_from = int(intervention_spec.get("swap_from_k", 0))
            swap_to = int(intervention_spec.get("swap_to_k", self.K))
            G_tgt = intervention_spec["G_target"].to(device)
            G_curr[:, swap_from:swap_to, :] = G_tgt[:, swap_from:swap_to, :]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        planner_times_ms = [(time.perf_counter() - t_plan0) * 1000.0]

        t_pre0 = time.perf_counter()
        self._active_g_seq = torch.zeros(B, prompt_len, self.d_model, device=device, dtype=G_curr.dtype)
        try:
            out = self.backbone(input_ids=idx, use_cache=True)
        finally:
            self._active_g_seq = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        past_kvs = out.past_key_values
        next_token = _sample_next_token(
            out.logits[:, -1, :], temperature=temperature, top_k=top_k, greedy=greedy, rng_generator=rng_generator
        )
        idx = torch.cat((idx, next_token), dim=1)

        active_k = torch.zeros(B, dtype=torch.long, device=device)
        accumulator = torch.zeros(B, device=device)
        tokens_in_chunk = torch.zeros(B, dtype=torch.long, device=device)
        window_boundaries: List[List[int]] = [[] for _ in range(B)]
        batch_arange = torch.arange(B, device=device)

        t_dec0 = time.perf_counter()
        for step in range(1, max_new_tokens):
            self._active_g_seq = G_curr[batch_arange, active_k, :].unsqueeze(1)
            try:
                out = self.backbone(
                    input_ids=next_token,
                    past_key_values=past_kvs,
                    use_cache=True,
                    output_hidden_states=True,
                )
            finally:
                self._active_g_seq = None

            past_kvs = out.past_key_values
            h_last = out.hidden_states[-1][:, -1, :].to(self.boundary_head.weight.dtype)
            b_logit = self.boundary_head(h_last).squeeze(-1)
            next_token = _sample_next_token(
                out.logits[:, -1, :], temperature=temperature, top_k=top_k, greedy=greedy, rng_generator=rng_generator
            )
            idx = torch.cat((idx, next_token), dim=1)
            tokens_in_chunk += 1

            if boundary_mode == "fixed":
                advance_mask = tokens_in_chunk >= chunk_size
            else:
                accumulator = accumulator + torch.sigmoid(b_logit)
                advance_mask = (accumulator >= 1.0) | (tokens_in_chunk >= max(chunk_size * 2, 1))

            for b in range(B):
                if bool(advance_mask[b].item()):
                    active_k[b] += 1
                    tokens_in_chunk[b] = 0
                    if boundary_mode == "dynamic":
                        accumulator[b] = max(0.0, float(accumulator[b].item()) - 1.0)
                    if int(active_k[b].item()) >= self.K:
                        t_rp0 = time.perf_counter()
                        G_curr[b : b + 1] = self.encode_prompt_waypoints(idx[b : b + 1, -planner_ctx_len:])
                        planner_times_ms.append((time.perf_counter() - t_rp0) * 1000.0)
                        active_k[b] = 0
                        accumulator[b] = 0.0
                        window_boundaries[b].append(prompt_len + step)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        tok_per_sec = ((max_new_tokens - 1) / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0

        return idx, {
            "num_planner_calls": len(planner_times_ms),
            "total_planner_ms": sum(planner_times_ms),
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "tokens_per_sec": tok_per_sec,
            "peak_vram_gb": peak_vram,
            "window_boundaries": window_boundaries,
        }
