import argparse
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

from models import MODERN_PRESETS, ModernBaselineLM, TGLModern


DOMAIN_PROMPTS: List[Tuple[str, str]] = [
    ("Technology", "In a surprising turn of events, the semiconductor manufacturer announced today that it will"),
    ("Medicine", "The latest clinical oncology study published in the medical journal reveals a new treatment for"),
    ("Economics", "Global bond markets experienced sharp structural shifts yesterday after central bank officials warned of"),
    ("Astrophysics", "Deep-field spectroscopic observations from the space telescope have uncovered an unexpected galaxy cluster that"),
    ("Law", "In a landmark appellate ruling on digital privacy and constitutional protections, the panel concluded that"),
    ("Climate", "Long-term ice core measurements across the Antarctic plateau indicate that atmospheric circulation patterns"),
    ("History", "Archival letters uncovered inside the fourteenth-century monastery library shed new light on how"),
    ("AI", "Modern transformer architectures face fundamental memory-bandwidth constraints during autoregressive decoding because"),
    ("Culinary", "Mastering traditional sourdough fermentation requires careful temperature control during bulk proofing so that"),
    ("Narrative", "Rain hammered steadily against the brass porthole as the navigator checked the faded chart and"),
]

DOMAIN_DESCRIPTIONS: Dict[str, str] = {
    "Technology": "semiconductor engineering software computing cloud hardware chips digital devices",
    "Medicine": "clinical oncology patients cellular therapy biomarkers hospital diagnosis treatment",
    "Economics": "inflation bond yields interest rates monetary policy fiscal markets gdp",
    "Astrophysics": "galaxies telescopes redshift cosmology gravitational lensing stars dark matter",
    "Law": "court ruling appellate constitutional statute jurisprudence legal precedent",
    "Climate": "atmospheric warming glaciers ocean currents carbon emissions precipitation",
    "History": "medieval manuscripts empire dynasty archaeological records chronicles",
    "AI": "neural networks transformer attention tokens kv cache inference training",
    "Culinary": "fermentation yeast flour dough crust baking kitchen recipe flavor",
    "Narrative": "storm voyage lantern harbor footsteps whisper captain twilight ship",
}


class Embedder:
    """Semantic sentence embedder with offline deterministic TF-IDF / char-ngram fallback."""

    def __init__(self, offline: bool = False):
        self.model = None
        if not offline:
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception as e:
                print(f"[Embedder] Falling back to offline char/word TF-IDF embedder ({e})")

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 64), dtype=np.float32)
        if self.model is not None:
            emb = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(emb, dtype=np.float32)
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=512)
        mat = vec.fit_transform([t if t.strip() else " " for t in texts]).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
        return mat / norms

    def similarity_pairs(self, texts_a: List[str], texts_b: List[str]) -> np.ndarray:
        assert len(texts_a) == len(texts_b)
        if not texts_a:
            return np.zeros((0,), dtype=np.float32)
        joined = texts_a + texts_b
        emb = self.encode(joined)
        ea, eb = emb[: len(texts_a)], emb[len(texts_a) :]
        return np.sum(ea * eb, axis=1)


def compute_ngram_repetition(token_ids: List[int], n: int = 4) -> float:
    if len(token_ids) < n:
        return 0.0
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return 100.0 * (1.0 - len(set(ngrams)) / len(ngrams))


def compute_distinct_n(token_ids: List[int], n: int = 2) -> float:
    if len(token_ids) < n:
        return 1.0
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def bootstrap_ci(values: List[float], n_boot: int = 500, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(arr, size=arr.size, replace=True))) for _ in range(n_boot)]
    return mean, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def split_sentences(text: str) -> List[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip().split()) >= 3]
    if not parts and text.strip():
        words = text.strip().split()
        step = max(8, len(words) // 4)
        parts = [" ".join(words[i : i + step]) for i in range(0, len(words), step) if words[i : i + step]]
    return parts


def failure_taxonomy_flags(text: str, token_ids: List[int], embedder: Embedder) -> Dict[str, bool]:
    rep_flag = compute_ngram_repetition(token_ids, n=4) > 15.0
    num_run_flag = bool(re.search(r"(?:\b\d+\b[\s,;]+){4,}\b\d+\b", text))
    fab_compound_flag = bool(re.search(r"\b[a-zA-Z]{6,}-\d+\b|\b[a-z]{16,}\b", text))
    words = text.split()
    if len(words) >= 24:
        first_chunk = " ".join(words[: len(words) // 4])
        last_chunk = " ".join(words[-len(words) // 4 :])
        drift_sim = float(embedder.similarity_pairs([first_chunk], [last_chunk])[0])
        drift_flag = drift_sim < 0.25
    else:
        drift_flag = False
    return {
        "loop_4gram_gt15": rep_flag,
        "malformed_numeric_run": num_run_flag,
        "fabricated_compound": fab_compound_flag,
        "topic_drift": drift_flag,
    }


def estimate_flops_per_token(model: torch.nn.Module, seq_len: int = 512) -> float:
    """Analytical forward FLOPs/token for autoregressive decoding (2 * active generator params + attention)."""
    if isinstance(model, TGLModern):
        gen_params = sum(p.numel() for p in model.generator.parameters())
        n_layers = model.num_layers
        d_model = model.d_model
    else:
        gen_params = sum(p.numel() for p in model.parameters())
        n_layers = model.num_layers
        d_model = model.d_model
    linear_flops = 2.0 * gen_params
    attn_flops = 4.0 * n_layers * seq_len * d_model
    return (linear_flops + attn_flops) / 1e6  # MFLOPs/tok


def load_or_build_models(args, vocab_size: int, device: torch.device) -> Dict[str, torch.nn.Module]:
    models_dict: Dict[str, torch.nn.Module] = {}
    if args.smoke_test:
        small_base_24 = dict(vocab_size=vocab_size, d_model=128, num_heads=4, d_ff=384, num_layers=6, max_seq_len=512)
        small_base_12 = dict(vocab_size=vocab_size, d_model=128, num_heads=4, d_ff=384, num_layers=3, max_seq_len=512)
        small_wide = dict(vocab_size=vocab_size, d_model=128, num_heads=4, d_ff=896, num_layers=3, max_seq_len=512)
        models_dict["24L_standard"] = ModernBaselineLM(**small_base_24).to(device)
        models_dict["12L_standard"] = ModernBaselineLM(**small_base_12).to(device)
        models_dict["12L_wide_ffn"] = ModernBaselineLM(**small_wide).to(device)
        models_dict["12L_tgl"] = TGLModern(
            vocab_size=vocab_size, d_model=128, num_heads=4, d_ff=384, num_layers=4,
            max_seq_len=512, K=4, planner_layers=2, symbiosis_mode="uncond_sg"
        ).to(device)
        return models_dict

    prefix = "colab_" if getattr(args, "tier", "hero_350m") == "colab_190m" else ""
    spec = [
        ("24L_standard", args.ckpt_24l, f"{prefix}24L_standard"),
        ("12L_standard", args.ckpt_12l, f"{prefix}12L_standard"),
        ("12L_wide_ffn", args.ckpt_12l_wide, f"{prefix}12L_wide_ffn"),
        ("12L_tgl", args.ckpt_tgl, f"{prefix}12L_tgl"),
    ]
    for name, ckpt_path, preset_name in spec:
        if ckpt_path and os.path.exists(ckpt_path):
            cfg = MODERN_PRESETS[preset_name].copy()
            mtype = cfg.pop("model_type")
            if mtype == "baseline_modern":
                m = ModernBaselineLM(vocab_size=vocab_size, **cfg)
            else:
                m = TGLModern(vocab_size=vocab_size, symbiosis_mode="uncond_sg", **cfg)
            state = torch.load(ckpt_path, map_location=device)
            sd = state.get("model_state_dict", state)
            m.load_state_dict(sd, strict=False)
            models_dict[name] = m.to(device).eval()
    return models_dict


def run_e1_efficiency(
    models_dict: Dict[str, torch.nn.Module],
    vocab_size: int,
    device: torch.device,
    gen_lengths: List[int],
    batch_sizes: List[int],
) -> Dict[str, Any]:
    """E1: End-to-End KV-Cached Latency, Multi-Window Planner Overhead, Peak VRAM, and FLOPs."""
    results: Dict[str, Any] = {}
    prompt = torch.randint(0, vocab_size, (1, 32), device=device)

    for name, model in models_dict.items():
        model.eval()
        results[name] = {
            "total_params": sum(p.numel() for p in model.parameters()),
            "kv_bytes_per_token_fp16": model.kv_cache_bytes_per_token(2),
            "mflops_per_tok": estimate_flops_per_token(model),
            "runs": {},
        }
        for B in batch_sizes:
            p_batch = prompt.expand(B, -1).contiguous()
            for L_gen in gen_lengths:
                key = f"B{B}_L{L_gen}"
                if isinstance(model, TGLModern):
                    _, tel = model.generate(
                        p_batch, max_new_tokens=L_gen, greedy=True, boundary_mode="fixed", chunk_size=32
                    )
                    total_ms = tel["prefill_ms"] + tel["total_planner_ms"] + tel["decode_ms"]
                    planner_pct = 100.0 * tel["total_planner_ms"] / max(total_ms, 1e-6)
                    results[name]["runs"][key] = {
                        "prefill_ms": tel["prefill_ms"],
                        "first_planner_ms": tel["first_planner_ms"],
                        "num_planner_calls": tel["num_planner_calls"],
                        "total_planner_ms": tel["total_planner_ms"],
                        "planner_wall_pct": planner_pct,
                        "decode_ms": tel["decode_ms"],
                        "tokens_per_sec_total": (B * L_gen) / max(total_ms / 1000.0, 1e-6),
                        "peak_vram_gb": tel["peak_vram_gb"],
                        "kv_cache_fp16_mb": (B * (32 + L_gen) * model.kv_cache_bytes_per_token(2)) / (1024**2),
                    }
                else:
                    _, tel = model.generate(p_batch, max_new_tokens=L_gen, greedy=True)
                    total_ms = tel["prefill_ms"] + tel["decode_ms"]
                    results[name]["runs"][key] = {
                        "prefill_ms": tel["prefill_ms"],
                        "decode_ms": tel["decode_ms"],
                        "tokens_per_sec_total": (B * L_gen) / max(total_ms / 1000.0, 1e-6),
                        "peak_vram_gb": tel["peak_vram_gb"],
                        "kv_cache_fp16_mb": (B * (32 + L_gen) * model.kv_cache_bytes_per_token(2)) / (1024**2),
                    }
    return results


def run_e2_long_context(
    models_dict: Dict[str, torch.nn.Module],
    tokenizer,
    embedder: Embedder,
    device: torch.device,
    num_prompts: int,
    milestones: List[int],
    seed: int = 42,
) -> Dict[str, Any]:
    """E2: Multi-Window Coherence (LSC, GSC, CWBC), Repetition Curves, CIs, Paired Tests & Taxonomy."""
    max_len = max(milestones)
    prompts = [(DOMAIN_PROMPTS[i % len(DOMAIN_PROMPTS)][0], DOMAIN_PROMPTS[i % len(DOMAIN_PROMPTS)][1]) for i in range(num_prompts)]
    per_model_data: Dict[str, Any] = {}
    detailed_samples: Dict[str, List[Dict[str, Any]]] = {}

    for name, model in models_dict.items():
        model.eval()
        rep_by_m: Dict[int, List[float]] = {m: [] for m in milestones}
        dist2_by_m: Dict[int, List[float]] = {m: [] for m in milestones}
        lsc_list: List[float] = []
        gsc_list: List[float] = []
        interior_lsc: List[float] = []
        seam_lsc: List[float] = []
        taxonomy_counts = {"loop_4gram_gt15": 0, "malformed_numeric_run": 0, "fabricated_compound": 0, "topic_drift": 0}
        samples_list: List[Dict[str, Any]] = []

        for idx_p, (domain, prompt_str) in enumerate(prompts):
            p_ids = tokenizer.encode(prompt_str)
            p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
            rng = torch.Generator(device=device).manual_seed(seed + idx_p)
            if isinstance(model, TGLModern):
                c_size = 56 if max_len >= 512 else 32
                p_ctx = 128 if max_len >= 512 else 64
                out_ids, tel = model.generate(
                    p_tensor, max_new_tokens=max_len, temperature=0.8, top_k=40,
                    rng_generator=rng, boundary_mode="dynamic", chunk_size=c_size, planner_ctx_len=p_ctx
                )
                boundaries = tel["window_boundaries"][0]
            else:
                out_ids, tel = model.generate(
                    p_tensor, max_new_tokens=max_len, temperature=0.8, top_k=40, rng_generator=rng
                )
                boundaries = []

            gen_tokens = out_ids[0, len(p_ids) :].tolist()
            full_text = tokenizer.decode(gen_tokens)
            for m_len in milestones:
                sub = gen_tokens[:m_len]
                rep_by_m[m_len].append(compute_ngram_repetition(sub, 4))
                dist2_by_m[m_len].append(compute_distinct_n(sub, 2))

            sents = split_sentences(full_text)
            if len(sents) >= 2:
                sims = embedder.similarity_pairs(sents[:-1], sents[1:])
                lsc_list.append(float(np.mean(sims)))
                gsc_list.append(float(embedder.similarity_pairs([sents[0]], [sents[-1]])[0]))

                # Cross-Window Boundary Coherence (CWBC): identify which sentence breaks straddle a window boundary
                if boundaries:
                    b_char_positions = []
                    cur_chars = 0
                    # Approximate token-to-char boundary mapping via prefix decoding
                    for wb in boundaries:
                        wb_rel = max(0, min(len(gen_tokens), wb - len(p_ids)))
                        b_char_positions.append(len(tokenizer.decode(gen_tokens[:wb_rel])))
                    sent_ends = []
                    search_pos = 0
                    for s in sents:
                        pos = full_text.find(s, search_pos)
                        pos = max(search_pos, pos) + len(s)
                        sent_ends.append(pos)
                        search_pos = pos
                    for s_idx, sim_val in enumerate(sims):
                        s_end = sent_ends[s_idx]
                        next_end = sent_ends[s_idx + 1]
                        crossed = any(s_end <= bp <= next_end for bp in b_char_positions)
                        if crossed:
                            seam_lsc.append(float(sim_val))
                        else:
                            interior_lsc.append(float(sim_val))
            else:
                lsc_list.append(0.0)
                gsc_list.append(0.0)

            flags = failure_taxonomy_flags(full_text, gen_tokens, embedder)
            for fk, fv in flags.items():
                if fv:
                    taxonomy_counts[fk] += 1

            if idx_p < 5:
                samples_list.append({"domain": domain, "prompt": prompt_str, "text": full_text[:500], "flags": flags})

        rep_summary = {}
        for m_len in milestones:
            mu, lo, hi = bootstrap_ci(rep_by_m[m_len])
            d_mu, d_lo, d_hi = bootstrap_ci(dist2_by_m[m_len])
            rep_summary[str(m_len)] = {
                "rep4_mean": mu,
                "rep4_ci95": [lo, hi],
                "distinct2_mean": d_mu,
                "distinct2_ci95": [d_lo, d_hi],
            }

        lsc_mu, lsc_lo, lsc_hi = bootstrap_ci(lsc_list)
        gsc_mu, gsc_lo, gsc_hi = bootstrap_ci(gsc_list)
        per_model_data[name] = {
            "milestones": rep_summary,
            "lsc": {"mean": lsc_mu, "ci95": [lsc_lo, lsc_hi], "raw": lsc_list},
            "gsc": {"mean": gsc_mu, "ci95": [gsc_lo, gsc_hi], "raw": gsc_list},
            "cwbc": {
                "interior_mean": float(np.mean(interior_lsc)) if interior_lsc else None,
                "seam_mean": float(np.mean(seam_lsc)) if seam_lsc else None,
                "num_seams": len(seam_lsc),
            },
            "failure_taxonomy_pct": {k: 100.0 * v / max(1, num_prompts) for k, v in taxonomy_counts.items()},
        }
        detailed_samples[name] = samples_list

    # Paired Wilcoxon signed-rank tests between TGL and baselines
    paired_tests: Dict[str, Any] = {}
    if "12L_tgl" in per_model_data:
        for base_name in ("12L_standard", "12L_wide_ffn", "24L_standard"):
            if base_name in per_model_data:
                lsc_t = per_model_data["12L_tgl"]["lsc"]["raw"]
                lsc_b = per_model_data[base_name]["lsc"]["raw"]
                gsc_t = per_model_data["12L_tgl"]["gsc"]["raw"]
                gsc_b = per_model_data[base_name]["gsc"]["raw"]
                try:
                    w_lsc, p_lsc = stats.wilcoxon(lsc_t, lsc_b)
                except ValueError:
                    w_lsc, p_lsc = 0.0, 1.0
                try:
                    w_gsc, p_gsc = stats.wilcoxon(gsc_t, gsc_b)
                except ValueError:
                    w_gsc, p_gsc = 0.0, 1.0
                paired_tests[f"tgl_vs_{base_name}"] = {
                    "lsc_stat": float(w_lsc),
                    "lsc_p": float(p_lsc),
                    "gsc_stat": float(w_gsc),
                    "gsc_p": float(p_gsc),
                }

    # Strip raw arrays before summary JSON return
    for name in per_model_data:
        per_model_data[name]["lsc"].pop("raw", None)
        per_model_data[name]["gsc"].pop("raw", None)

    return {"models": per_model_data, "paired_tests": paired_tests, "samples": detailed_samples}


def run_e3_steering_and_probing(
    tgl_model: TGLModern,
    tokenizer,
    embedder: Embedder,
    device: torch.device,
    num_pairs: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """E3: Controlled Shared-Seed Causal Steering (N pairs) & Future-Segment Linear Probing."""
    tgl_model.eval()
    chunk_size = 24
    swap_from = min(1, tgl_model.K - 1)
    swap_to = min(swap_from + max(2, tgl_model.K // 2), tgl_model.K)
    gen_len = min(tgl_model.K * chunk_size, 160)

    pairs: List[Tuple[Tuple[str, str], Tuple[str, str]]] = []
    n_dom = len(DOMAIN_PROMPTS)
    for i in range(num_pairs):
        a = DOMAIN_PROMPTS[i % n_dom]
        b = DOMAIN_PROMPTS[(i + 1 + (i // n_dom)) % n_dom]
        if a[0] == b[0]:
            b = DOMAIN_PROMPTS[(i + 2) % n_dom]
        pairs.append((a, b))

    orig_suffixes, intv_suffixes, target_descs, source_descs = [], [], [], []
    exact_prefix_matches = 0
    divergence_count = 0
    loop_break_orig_loop = 0
    loop_break_fixed = 0

    for i, ((dom_a, p_a), (dom_b, p_b)) in enumerate(pairs):
        ids_a = tokenizer.encode(p_a)
        ids_b = tokenizer.encode(p_b)
        t_a = torch.tensor([ids_a], dtype=torch.long, device=device)
        t_b = torch.tensor([ids_b], dtype=torch.long, device=device)

        G_B = tgl_model.encode_prompt_waypoints(t_b)
        rng1 = torch.Generator(device=device).manual_seed(seed + i)
        rng2 = torch.Generator(device=device).manual_seed(seed + i)

        out_orig, _ = tgl_model.generate(
            t_a, max_new_tokens=gen_len, temperature=0.8, top_k=40,
            rng_generator=rng1, boundary_mode="fixed", chunk_size=chunk_size
        )
        out_intv, _ = tgl_model.generate(
            t_a, max_new_tokens=gen_len, temperature=0.8, top_k=40,
            rng_generator=rng2, boundary_mode="fixed", chunk_size=chunk_size,
            intervention_spec={"G_target": G_B, "swap_from_k": swap_from, "swap_to_k": swap_to},
        )

        seq_o = out_orig[0, len(ids_a) :].tolist()
        seq_i = out_intv[0, len(ids_a) :].tolist()
        swap_tok = swap_from * chunk_size
        if seq_o[:swap_tok] == seq_i[:swap_tok]:
            exact_prefix_matches += 1
        if seq_o[swap_tok:] != seq_i[swap_tok:]:
            divergence_count += 1

        if compute_ngram_repetition(seq_o, 4) > 10.0:
            loop_break_orig_loop += 1
            if compute_ngram_repetition(seq_i, 4) < compute_ngram_repetition(seq_o, 4) * 0.5:
                loop_break_fixed += 1

        orig_suffixes.append(tokenizer.decode(seq_o[swap_tok:]))
        intv_suffixes.append(tokenizer.decode(seq_i[swap_tok:]))
        source_descs.append(DOMAIN_DESCRIPTIONS[dom_a])
        target_descs.append(DOMAIN_DESCRIPTIONS[dom_b])

    sim_orig_tgt = embedder.similarity_pairs(orig_suffixes, target_descs)
    sim_intv_tgt = embedder.similarity_pairs(intv_suffixes, target_descs)
    sim_orig_src = embedder.similarity_pairs(orig_suffixes, source_descs)
    sim_intv_src = embedder.similarity_pairs(intv_suffixes, source_descs)

    deltas = sim_intv_tgt - sim_orig_tgt
    try:
        _, p_steer = stats.wilcoxon(sim_intv_tgt, sim_orig_tgt)
    except ValueError:
        p_steer = 1.0

    topic_flip_intv = float(np.mean(sim_intv_tgt > sim_intv_src)) * 100.0
    topic_flip_orig = float(np.mean(sim_orig_tgt > sim_orig_src)) * 100.0

    # Capture up to 5 diverse qualitative steering examples for downstream inspection/panels
    steering_samples: List[Dict[str, Any]] = []
    seen_domains = set()
    ranked_indices = np.argsort(-deltas).tolist()
    for r_idx in ranked_indices:
        (dom_a, p_a), (dom_b, p_b) = pairs[r_idx]
        if dom_a in seen_domains and len(ranked_indices) > 5:
            continue
        seen_domains.add(dom_a)
        steering_samples.append({
            "dom_a": dom_a,
            "dom_b": dom_b,
            "prompt_a": p_a,
            "prompt_b": p_b,
            "orig_suffix": orig_suffixes[r_idx][:600],
            "intv_suffix": intv_suffixes[r_idx][:600],
            "delta_sim": float(deltas[r_idx]),
            "sim_orig_tgt": float(sim_orig_tgt[r_idx]),
            "sim_intv_tgt": float(sim_intv_tgt[r_idx]),
        })
        if len(steering_samples) >= 5:
            break

    # Future-Segment Linear Probing: probe unseen-prompt waypoints G[:, k, :] vs prompt-mean vs shuffled G
    probe_templates = [
        "{p}",
        "Analysts reviewing recent developments noted that {p_low}",
        "In a detailed follow-up report on this topic, observers emphasized that {p_low}",
        "Historical context further demonstrates why {p_low}",
    ]
    probe_records = []
    for dom, p_str in DOMAIN_PROMPTS:
        p_low = p_str[0].lower() + p_str[1:]
        for tmpl_idx, tmpl in enumerate(probe_templates):
            probe_records.append((dom, tmpl.format(p=p_str, p_low=p_low)))

    prompt_indices = np.random.default_rng(seed).permutation(len(probe_records))
    p_split = max(1, int(0.7 * len(probe_records)))
    train_prompt_set = set(prompt_indices[:p_split].tolist())

    X_G, X_G_shuf, X_prompt_mean, Y_topic, Y_emb_texts, is_train_mask = [], [], [], [], [], []
    for p_idx, (dom, full_p) in enumerate(probe_records):
        p_ids = tokenizer.encode(full_p)
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            G = tgl_model.encode_prompt_waypoints(p_tensor)  # (1, K, D)
            p_emb = tgl_model.generator.token_embed(p_tensor).mean(dim=1).squeeze(0).cpu().numpy()
            g_np = G.squeeze(0).cpu().numpy()
            perm = np.random.default_rng(seed + p_idx).permutation(tgl_model.K)
            in_tr = p_idx in train_prompt_set
            for k_idx in range(tgl_model.K):
                X_G.append(g_np[k_idx])
                X_G_shuf.append(g_np[perm[k_idx]])
                X_prompt_mean.append(p_emb)
                Y_topic.append(dom)
                Y_emb_texts.append(DOMAIN_DESCRIPTIONS[dom])
                is_train_mask.append(in_tr)

    X_G_arr = np.asarray(X_G, dtype=np.float32)
    X_shuf_arr = np.asarray(X_G_shuf, dtype=np.float32)
    X_pm_arr = np.asarray(X_prompt_mean, dtype=np.float32)
    Y_emb = embedder.encode(Y_emb_texts)
    Y_lbl = np.asarray(Y_topic)
    tr = np.asarray(is_train_mask, dtype=bool)
    te = ~tr
    if not te.any():
        te = tr

    def _run_probe(X_feat):
        clf = LogisticRegression(max_iter=300)
        clf.fit(X_feat[tr], Y_lbl[tr])
        acc = float(clf.score(X_feat[te], Y_lbl[te])) * 100.0
        reg = Ridge(alpha=1.0)
        reg.fit(X_feat[tr], Y_emb[tr])
        pred = reg.predict(X_feat[te])
        pred_n = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-8)
        true_n = Y_emb[te] / (np.linalg.norm(Y_emb[te], axis=1, keepdims=True) + 1e-8)
        cos = float(np.mean(np.sum(pred_n * true_n, axis=1)))
        return {"topic_probe_acc_pct": acc, "embedding_ridge_cos": cos}

    return {
        "num_pairs": num_pairs,
        "controlled_pre_swap_exact_identity_pct": 100.0 * exact_prefix_matches / max(1, num_pairs),
        "continuation_divergence_pct": 100.0 * divergence_count / max(1, num_pairs),
        "mean_sim_orig_with_target": float(np.mean(sim_orig_tgt)),
        "mean_sim_intv_with_target": float(np.mean(sim_intv_tgt)),
        "mean_directional_steering_shift": float(np.mean(deltas)),
        "steering_success_pct": float(np.mean(deltas > 0)) * 100.0,
        "wilcoxon_p_value": float(p_steer),
        "zero_shot_topic_flip_orig_pct": topic_flip_orig,
        "zero_shot_topic_flip_intv_pct": topic_flip_intv,
        "loop_break_rate_pct": (100.0 * loop_break_fixed / loop_break_orig_loop) if loop_break_orig_loop > 0 else None,
        "linear_probing": {
            "waypoints_G": _run_probe(X_G_arr),
            "shuffled_waypoints": _run_probe(X_shuf_arr),
            "prompt_mean_embed": _run_probe(X_pm_arr),
        },
        "steering_samples": steering_samples,
    }


def _svd_effective_rank(mat: torch.Tensor) -> float:
    x = mat.float().reshape(-1, mat.size(-1))
    x = x - x.mean(dim=0, keepdim=True)
    if x.size(0) < 2:
        return 1.0
    s = torch.linalg.svdvals(x)
    p = s / (s.sum() + 1e-12)
    p = p[p > 1e-12]
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())


@torch.no_grad()
def run_e4_diagnostics(
    tgl_model: TGLModern,
    tokenizer,
    device: torch.device,
    seq_len: int = 128,
    prompt_len: int = 32,
    test_loader=None,
    max_batches: int = 32,
) -> Dict[str, Any]:
    """E4: Latent Space Variance, Off-Diagonal Cosine, Waypoint Rank, Generator Rank & Corruptions."""
    tgl_model.eval()
    if test_loader is not None:
        batches = []
        for bi, b in enumerate(test_loader):
            if bi >= max_batches:
                break
            batches.append(b)
    else:
        batch_tokens = []
        for _, p_str in DOMAIN_PROMPTS:
            ids = tokenizer.encode(p_str)
            if len(ids) < seq_len:
                ids = ids + [ids[-1] if ids else 0] * (seq_len - len(ids))
            else:
                ids = ids[:seq_len]
            batch_tokens.append(ids)
        idx_fallback = torch.tensor(batch_tokens, dtype=torch.long)
        tgt_fallback = torch.roll(idx_fallback, shifts=-1, dims=1)
        tgt_fallback[:, -1] = -1
        batches = [(idx_fallback, tgt_fallback)]

    losses = {m: 0.0 for m in ("normal", "zero", "random", "shuffle", "cross_swap")}
    G_all, H_all, cos_all, var_list, l2_list = [], [], [], [], []
    g_ret_acc, t_ret_acc, n_batches = 0.0, 0.0, 0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            B_cur, N_cur = x.shape
            p_len = min(prompt_len, N_cur - tgl_model.K)

            for mode in (None, "zero", "random", "shuffle"):
                label = mode if mode is not None else "normal"
                _, G_cur, _, l_txt, _, _ = tgl_model(x, prompt_len=p_len, targets=y, ablation_mode=mode)
                losses[label] += float(l_txt.item())

            _, G, _, _, _, _ = tgl_model(x, prompt_len=p_len, targets=y)
            G_f = G.float()
            var_list.append(float(G_f.var(dim=0).mean().item()))
            l2_list.append(float(torch.norm(G_f, dim=-1).mean().item()))

            G_norm = F.normalize(G_f, p=2, dim=-1)
            cos_mats = torch.bmm(G_norm, G_norm.transpose(1, 2))
            eye = torch.eye(tgl_model.K, device=device).bool().unsqueeze(0)
            cos_all.append(float(cos_mats.masked_select(~eye).mean().item()))

            h_mid, cos_r, sin_r, _ = tgl_model.generator.forward_lower(x, past_key_values=None, use_cache=False)
            hidden, _ = tgl_model.generator.forward_upper(h_mid, cos_r, sin_r, g_seq=None, past_key_values=None, use_cache=False)

            G_swap = torch.roll(G, shifts=1, dims=0) if B_cur > 1 else G
            g_swap_seq, _, C_e4 = tgl_model._build_training_trajectory(G_swap, N=N_cur, prompt_len=p_len)
            hu_swap, _ = tgl_model.generator.forward_upper(h_mid, cos_r, sin_r, g_seq=g_swap_seq, past_key_values=None, use_cache=False)
            logits_swap = tgl_model.generator.lm_head(hu_swap)
            l_swap = F.cross_entropy(
                logits_swap[:, p_len - 1 :, :].reshape(-1, logits_swap.size(-1)),
                y[:, p_len - 1 :].reshape(-1),
                ignore_index=-1,
            )
            losses["cross_swap"] += float(l_swap.item())

            H_uncond = tgl_model._pool_chunk_states(hidden, c_start=p_len, c_end=N_cur, K=tgl_model.K, C=C_e4).float()
            H_c = H_uncond - H_uncond.mean(dim=(0, 1), keepdim=True)
            g_n = F.normalize(tgl_model.forecasting_head(G).float(), p=2, dim=-1)
            h_n = F.normalize(H_c, p=2, dim=-1)
            K_e4 = tgl_model.K
            g_sim = torch.matmul(g_n.reshape(B_cur * K_e4, -1), h_n.reshape(B_cur * K_e4, -1).T)
            g_ret_acc += float((g_sim.argmax(dim=-1) == torch.arange(B_cur * K_e4, device=device)).float().mean().item()) * 100.0
            t_sim = torch.bmm(g_n, h_n.transpose(1, 2))
            t_ret_acc += float((t_sim.argmax(dim=-1) == torch.arange(K_e4, device=device).unsqueeze(0)).float().mean().item()) * 100.0

            if len(G_all) < 8:
                G_all.append(G_f.cpu())
                stride = 16 if N_cur >= 512 else 1
                H_all.append(hidden[:, p_len::stride].float().cpu())

            n_batches += 1

    corruptions = {k: float(math.exp(min(v / max(1, n_batches), 20.0))) for k, v in losses.items()}
    return {
        "num_eval_batches": n_batches,
        "mean_waypoint_variance": float(np.mean(var_list)),
        "mean_waypoint_l2_norm": float(np.mean(l2_list)),
        "mean_off_diagonal_cosine": float(np.mean(cos_all)),
        "waypoint_svd_effective_rank": _svd_effective_rank(torch.cat(G_all, dim=0)),
        "generator_hidden_effective_rank": _svd_effective_rank(torch.cat(H_all, dim=0)),
        "global_retrieval_top1_pct": g_ret_acc / max(1, n_batches),
        "in_seq_temporal_top1_pct": t_ret_acc / max(1, n_batches),
        "zero_shot_corruption_ppl": corruptions,
    }


def main():
    parser = argparse.ArgumentParser(description="ICML Unified Evaluation, Probing & Steering Suite")
    parser.add_argument("--ckpt_24l", type=str, default=None)
    parser.add_argument("--ckpt_12l", type=str, default=None)
    parser.add_argument("--ckpt_12l_wide", type=str, default=None)
    parser.add_argument("--ckpt_tgl", type=str, default=None)
    parser.add_argument("--tier", type=str, default="hero_350m", choices=["hero_350m", "colab_190m"])
    parser.add_argument("--num_prompts", type=int, default=100)
    parser.add_argument("--num_pairs", type=int, default=100)
    parser.add_argument("--gen_lengths", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline_embedder", action="store_true")
    parser.add_argument("--smoke_test", action="store_true", help="Run fast offline verification on tiny models")
    parser.add_argument("--e4_only", action="store_true", help="Only update E4_diagnostics in out_json using real test split")
    parser.add_argument("--dataset", type=str, default="openwebtext-10")
    parser.add_argument("--max_tokens", type=int, default=300_000_000)
    parser.add_argument("--e4_seq_len", type=int, default=1024)
    parser.add_argument("--e4_prompt_len", type=int, default=128)
    parser.add_argument("--out_json", type=str, default="icml_eval_results.json")
    parser.add_argument("--out_details", type=str, default="icml_eval_detailed.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from dataset import CharTokenizer

    if args.smoke_test:
        sample_corpus = " ".join(p for _, p in DOMAIN_PROMPTS) + " " + " ".join(DOMAIN_DESCRIPTIONS.values())
        tokenizer = CharTokenizer(sample_corpus + "0123456789.,!?;:\n")
        num_prompts = 6
        num_pairs = 6
        gen_lengths = [64, 128]
        batch_sizes = [1, 2]
        milestones = [32, 64]
        offline_emb = True
    else:
        from dataset import GPT2TokenizerWrapper

        tokenizer = GPT2TokenizerWrapper()
        num_prompts = args.num_prompts
        num_pairs = args.num_pairs
        gen_lengths = args.gen_lengths
        batch_sizes = args.batch_sizes
        milestones = sorted(set([m for m in [128, 256, 512, 1024, 2048] if m <= max(gen_lengths)]))
        offline_emb = args.offline_embedder

    if args.e4_only:
        e4_args = argparse.Namespace(**vars(args))
        if not args.smoke_test:
            e4_args.ckpt_24l = None
            e4_args.ckpt_12l = None
            e4_args.ckpt_12l_wide = None
        models_dict = load_or_build_models(e4_args, tokenizer.vocab_size, device)
        assert "12L_tgl" in models_dict, "Provide --ckpt_tgl (or --smoke_test) for --e4_only."
        tgl_m = models_dict["12L_tgl"]
        assert isinstance(tgl_m, TGLModern)

        e4_loader = None
        e4_seq_len = 128 if args.smoke_test else args.e4_seq_len
        e4_prompt_len = 32 if args.smoke_test else args.e4_prompt_len
        if not args.smoke_test:
            from torch.utils.data import DataLoader
            from dataset import get_dataset_and_tokenizer

            _, _, test_ds, _ = get_dataset_and_tokenizer(
                dataset_name=args.dataset, max_seq_len=e4_seq_len, return_test=True, max_tokens=args.max_tokens
            )
            e4_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

        e4 = run_e4_diagnostics(tgl_m, tokenizer, device, seq_len=e4_seq_len, prompt_len=e4_prompt_len, test_loader=e4_loader)
        existing: Dict[str, Any] = {}
        if os.path.exists(args.out_json):
            with open(args.out_json, "r", encoding="utf-8") as f:
                existing = json.load(f)
        existing["E4_diagnostics"] = e4
        tmp_json = args.out_json + ".tmp"
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=4)
        os.replace(tmp_json, args.out_json)
        print("Updated E4_diagnostics in", args.out_json, "->", json.dumps(e4, indent=2))
        return

    embedder = Embedder(offline=offline_emb)
    models_dict = load_or_build_models(args, tokenizer.vocab_size, device)
    assert len(models_dict) > 0, "No models loaded. Pass checkpoint paths or --smoke_test."

    t0 = time.time()
    e1 = run_e1_efficiency(models_dict, tokenizer.vocab_size, device, gen_lengths, batch_sizes)
    e2_full = run_e2_long_context(models_dict, tokenizer, embedder, device, num_prompts, milestones, seed=args.seed)
    e2_summary = {"models": e2_full["models"], "paired_tests": e2_full["paired_tests"]}

    e3 = {}
    e4 = {}
    steering_samples: List[Dict[str, Any]] = []
    if "12L_tgl" in models_dict:
        tgl_m = models_dict["12L_tgl"]
        assert isinstance(tgl_m, TGLModern)
        e3 = run_e3_steering_and_probing(tgl_m, tokenizer, embedder, device, num_pairs, seed=args.seed)
        steering_samples = e3.pop("steering_samples", [])
        e4_loader = None
        e4_seq_len = 128 if args.smoke_test else args.e4_seq_len
        e4_prompt_len = 32 if args.smoke_test else args.e4_prompt_len
        if not args.smoke_test:
            try:
                from torch.utils.data import DataLoader
                from dataset import get_dataset_and_tokenizer

                _, _, test_ds, _ = get_dataset_and_tokenizer(
                    dataset_name=args.dataset, max_seq_len=e4_seq_len, return_test=True, max_tokens=args.max_tokens
                )
                e4_loader = DataLoader(test_ds, batch_size=8, shuffle=False)
            except Exception as exc:
                print(f"[E4] Falling back to prompt diagnostics ({exc})")
        e4 = run_e4_diagnostics(tgl_m, tokenizer, device, seq_len=e4_seq_len, prompt_len=e4_prompt_len, test_loader=e4_loader)

    results = {
        "metadata": {
            "device": str(device),
            "smoke_test": args.smoke_test,
            "num_prompts": num_prompts,
            "num_pairs": num_pairs,
            "elapsed_sec": time.time() - t0,
        },
        "E1_efficiency": e1,
        "E2_long_context": e2_summary,
        "E3_steering_and_probing": e3,
        "E4_diagnostics": e4,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    with open(args.out_details, "w", encoding="utf-8") as f:
        json.dump({"samples": e2_full["samples"], "steering_samples": steering_samples}, f, indent=4)

    print(f"Saved ICML evaluation summary to {args.out_json} in {results['metadata']['elapsed_sec']:.2f}s")


if __name__ == "__main__":
    main()
