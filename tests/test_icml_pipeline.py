import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import math
import re
import subprocess
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models import MODERN_PRESETS, ModernBaselineLM, TGLModern, fused_rmsnorm_film
from models.modern_backbone import RMSNorm


class TestICMLPipeline(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_preset_params_and_kv_parity(self):
        """Verify 12L_wide_ffn matches 12L_tgl in parameter budget (~320M) and halves KV-cache vs 24L."""
        m24 = MODERN_PRESETS["24L_standard"]
        m12 = MODERN_PRESETS["12L_standard"]
        mw = MODERN_PRESETS["12L_wide_ffn"]
        mtgl = MODERN_PRESETS["12L_tgl"]

        def count_base_params(c):
            v, d, l, ff = 50257, c["d_model"], c["num_layers"], c["d_ff"]
            return v * d + d + l * (4 * d * d + 3 * d * ff + 2 * d)

        p24 = count_base_params(m24)
        p12 = count_base_params(m12)
        pw = count_base_params(mw)
        ptgl = (
            count_base_params(mtgl)
            + (mtgl["num_layers"] // 2) * (2 * (mtgl["d_model"] * 2 * mtgl["d_model"] + 2 * mtgl["d_model"]))
            + mtgl["planner_layers"] * (12 * mtgl["d_model"] ** 2 + 6 * mtgl["d_model"] * mtgl["d_ff"])
        )
        # Wide-FFN matches TGL active params within 2% while sharing exact 50% KV depth (12 vs 24 layers)
        rel_diff = abs(pw - ptgl) / ptgl
        self.assertLess(rel_diff, 0.02, f"Wide-FFN ({pw:,}) vs TGL ({ptgl:,}) rel diff {rel_diff:.4f}")
        self.assertEqual(mw["num_layers"] * 2, m24["num_layers"])
        self.assertGreater(p24, p12)

        # Also verify Colab Pro ~190M presets match parameter & KV parity cleanly
        cw = MODERN_PRESETS["colab_12L_wide_ffn"]
        ct = MODERN_PRESETS["colab_12L_tgl"]
        c_pw = count_base_params(cw)
        c_pt = (
            count_base_params(ct)
            + (ct["num_layers"] // 2) * (2 * (ct["d_model"] * 2 * ct["d_model"] + 2 * ct["d_model"]))
            + ct["planner_layers"] * (12 * ct["d_model"] ** 2 + 6 * ct["d_model"] * ct["d_ff"])
        )
        self.assertLess(abs(c_pw - c_pt) / c_pt, 0.02)

    def test_drive_sync_and_crash_recovery_resume(self):
        """Verify step+time checkpointing, atomic Drive sync, and clean VM restore/resume."""
        import shutil
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        py = sys.executable
        with tempfile.TemporaryDirectory() as tmpdir:
            local_ckpt = os.path.join(tmpdir, "local_ckpt")
            drive_sync = os.path.join(tmpdir, "drive_sync")
            metrics_p = os.path.join(tmpdir, "metrics.json")

            base_cmd = [
                py, os.path.join(root, "train.py"),
                "--model_type", "tgl_modern",
                "--dataset", "shakespeare",
                "--force_char_tokenizer",
                "--d_model", "64",
                "--num_heads", "4",
                "--d_ff", "128",
                "--num_layers", "2",
                "--max_seq_len", "64",
                "--prompt_len", "16",
                "--K", "4",
                "--planner_layers", "1",
                "--batch_size", "4",
                "--accumulate_steps", "1",
                "--epochs", "1",
                "--max_steps_per_epoch", "2",
                "--save_every_steps", "1",
                "--save_every_minutes", "0.01",
                "--drive_sync_dir", drive_sync,
                "--num_workers", "0",
                "--precision", "fp32",
                "--checkpoint_dir", local_ckpt,
                "--metrics_file", metrics_p,
            ]
            # Run 1: produces checkpoints and mirrors them atomically to drive_sync
            subprocess.run(base_cmd + ["--restart_fresh"], check=True, cwd=root)
            self.assertTrue(os.path.exists(os.path.join(drive_sync, "latest_checkpoint_tgl_modern.pt")))
            self.assertTrue(os.path.exists(os.path.join(drive_sync, "best_model_tgl_modern.pt")))
            self.assertTrue(os.path.exists(os.path.join(drive_sync, "metrics.json")))

            # Simulate Colab disconnect wiping local VM files while Drive persists
            shutil.rmtree(local_ckpt)
            os.remove(metrics_p)

            # Run 2 without --restart_fresh must restore from drive_sync and complete cleanly
            res = subprocess.run(base_cmd, check=True, cwd=root, capture_output=True, text=True)
            self.assertIn("[Drive Restore]", res.stdout)
            self.assertTrue(os.path.exists(os.path.join(local_ckpt, "shakespeare", "latest_checkpoint_tgl_modern.pt")))

    def test_fused_rmsnorm_film_equivalence(self):
        x = torch.randn(2, 16, 64)
        rms = RMSNorm(64)
        nn_w = rms.weight
        with torch.no_grad():
            nn_w.normal_(mean=1.0, std=0.1)
        gamma = torch.randn(2, 16, 64) * 0.2
        beta = torch.randn(2, 16, 64) * 0.2

        unfused = rms(x) * (1.0 + gamma) + beta
        fused = fused_rmsnorm_film(x, nn_w, gamma, beta, eps=rms.eps)
        max_diff = (unfused - fused).abs().max().item()
        self.assertLess(max_diff, 1e-5)

    def test_kv_cache_equivalence_baseline_and_tgl(self):
        vocab, d, h, ff = 128, 64, 4, 192
        base = ModernBaselineLM(vocab_size=vocab, d_model=d, num_heads=h, d_ff=ff, num_layers=4, max_seq_len=128)
        base.eval()
        idx = torch.randint(0, vocab, (2, 20))
        with torch.no_grad():
            full_logits, _ = base(idx)
            logits_pre, pkv, _ = base.forward_with_cache(idx[:, :12], use_cache=True)
            step_logits = [logits_pre]
            for t in range(12, 20):
                lt, pkv, _ = base.forward_with_cache(idx[:, t : t + 1], past_key_values=pkv, use_cache=True)
                step_logits.append(lt)
            inc_logits = torch.cat(step_logits, dim=1)
        self.assertLess((full_logits - inc_logits).abs().max().item(), 1e-4)

        tgl = TGLModern(vocab_size=vocab, d_model=d, num_heads=h, d_ff=ff, num_layers=4, K=4, planner_layers=2)
        tgl.eval()
        # Non-zero FiLM & gate weights so modulation + gating actually matter during KV equivalence test
        with torch.no_grad():
            for blk in tgl.generator.layers:
                if blk.use_film:
                    blk.film_1.weight.normal_(0, 0.05)
                    blk.film_2.weight.normal_(0, 0.05)
                    blk.film_gate_1.weight.normal_(0, 0.2)
                    blk.film_gate_1.bias.normal_(0, 0.2)
                    blk.film_gate_2.weight.normal_(0, 0.2)
                    blk.film_gate_2.bias.normal_(0, 0.2)
            g_seq = torch.randn(2, 20, d)
            full_t, _, _, _ = tgl.generator.forward_with_cache(idx, g_seq=g_seq, use_cache=False)
            l_pre, _, pkv_t, _ = tgl.generator.forward_with_cache(idx[:, :10], g_seq=g_seq[:, :10, :], use_cache=True)
            steps_t = [l_pre]
            for t in range(10, 20):
                lt, _, pkv_t, _ = tgl.generator.forward_with_cache(
                    idx[:, t : t + 1], g_seq=g_seq[:, t : t + 1, :], past_key_values=pkv_t, use_cache=True
                )
                steps_t.append(lt)
            inc_t = torch.cat(steps_t, dim=1)
        self.assertLess((full_t - inc_t).abs().max().item(), 1e-4)

    def test_zero_film_leakage_and_gradient_routing(self):
        vocab, d, h, ff, layers = 100, 64, 4, 192, 4
        idx = torch.randint(0, vocab, (2, 32))

        # 1. Verify zero FiLM leakage into uncond_sg target representations
        m = TGLModern(vocab, d, h, ff, layers, K=4, planner_layers=2, symbiosis_mode="uncond_sg", dropout=0.0)
        m.eval()
        with torch.no_grad():
            for blk in m.generator.layers:
                if blk.use_film:
                    blk.film_1.weight.normal_(0, 0.2)
                    blk.film_2.weight.normal_(0, 0.2)
            l1, _, _, _, _, _ = m(idx, prompt_len=8, targets=idx, ablation_mode=None)
            l2, _, _, _, _, _ = m(idx, prompt_len=8, targets=idx, ablation_mode="zero")
            self.assertGreater((l1 - l2).abs().max().item(), 1e-3, "Non-zero FiLM should change logits")

            h_mid, cos, sin, _ = m.generator.forward_lower(idx, use_cache=False)
            h_unc1, _ = m.generator.forward_upper(h_mid, cos, sin, g_seq=None, use_cache=False)
            h_unc2, _ = m.generator.forward_upper(h_mid, cos, sin, g_seq=None, use_cache=False)
            self.assertEqual((h_unc1 - h_unc2).abs().max().item(), 0.0)

        # 2. Gradient routing in uncond_sg: loss_forecasting must NOT touch generator weights
        m.train()
        m.zero_grad()
        _, _, _, _, loss_fore, _ = m(idx, prompt_len=8, targets=idx)
        loss_fore.backward()
        gen_grad_norm = sum(p.grad.abs().sum().item() for p in m.generator.parameters() if p.grad is not None)
        plan_grad_norm = sum(p.grad.abs().sum().item() for p in m.planner.parameters() if p.grad is not None)
        self.assertEqual(gen_grad_norm, 0.0, "Generator must receive ZERO grad from loss_forecasting in uncond_sg")
        self.assertGreater(plan_grad_norm, 0.0)

        # 3. Gradient routing in no_sg: loss_forecasting DOES reach generator weights
        m_nosg = TGLModern(vocab, d, h, ff, layers, K=4, planner_layers=2, symbiosis_mode="no_sg", dropout=0.0)
        m_nosg.train()
        m_nosg.zero_grad()
        _, _, _, _, lf_nosg, _ = m_nosg(idx, prompt_len=8, targets=idx)
        lf_nosg.backward()
        gen_grad_nosg = sum(p.grad.abs().sum().item() for p in m_nosg.generator.parameters() if p.grad is not None)
        self.assertGreater(gen_grad_nosg, 0.0)

        # 4. EMA teacher mode: generator_ema receives zero grad and updates cleanly
        m_ema = TGLModern(vocab, d, h, ff, layers, K=4, planner_layers=2, symbiosis_mode="ema", dropout=0.0)
        assert m_ema.generator_ema is not None
        self.assertFalse(any(p.requires_grad for p in m_ema.generator_ema.parameters()))
        w_before = m_ema.generator_ema.layers[0].attn.W_Q.weight.clone()
        with torch.no_grad():
            m_ema.generator.layers[0].attn.W_Q.weight.add_(1.0)
        m_ema.update_ema(decay=0.5)
        self.assertGreater((m_ema.generator_ema.layers[0].attn.W_Q.weight - w_before).abs().sum().item(), 0.0)

    def test_multi_window_prompt_drop_and_eval_fairness(self):
        from torch.utils.data import DataLoader, TensorDataset
        from train import evaluate_model

        vocab, d, h, ff, layers = 100, 64, 4, 128, 4
        idx = torch.randint(0, vocab, (4, 64))
        targets = torch.randint(0, vocab, (4, 64))

        m = TGLModern(
            vocab, d, h, ff, layers, max_seq_len=64, K=4, planner_layers=2,
            symbiosis_mode="uncond_sg", prompt_attn_drop_p=0.5, train_windows=2, dropout=0.0,
        )
        m.train()
        m.zero_grad()
        logits, G, b_logits, l_txt, l_fore, l_bnd = m(idx, prompt_len=16, targets=targets)
        self.assertEqual(G.shape, (4, 4, d))
        self.assertTrue(torch.isfinite(l_txt))
        self.assertTrue(torch.isfinite(l_fore))
        self.assertTrue(torch.isfinite(l_bnd))

        # Dual-Scale InfoNCE in uncond_sg must send ZERO grad to generator
        l_fore.backward()
        gen_grad_norm = sum(p.grad.abs().sum().item() for p in m.generator.parameters() if p.grad is not None)
        plan_grad_norm = sum(p.grad.abs().sum().item() for p in m.planner.parameters() if p.grad is not None)
        self.assertEqual(gen_grad_norm, 0.0)
        self.assertGreater(plan_grad_norm, 0.0)

        # Full joint loss step stays finite across all trainable parameters
        m.zero_grad()
        _, _, _, l_txt2, l_fore2, l_bnd2 = m(idx, prompt_len=16, targets=targets)
        (l_txt2 + 0.5 * l_fore2 + 0.05 * l_bnd2).backward()
        for p in m.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

        # Eval mode must be deterministic regardless of prompt_attn_drop_p
        m.eval()
        with torch.no_grad():
            l_ev1, _, _, lt1, lf1, _ = m(idx, prompt_len=16, targets=targets)
            l_ev2, _, _, lt2, lf2, _ = m(idx, prompt_len=16, targets=targets)
            self.assertEqual((l_ev1 - l_ev2).abs().max().item(), 0.0)
            self.assertAlmostEqual(float(lt1.item()), float(lt2.item()), places=6)
            self.assertAlmostEqual(float(lf1.item()), float(lf2.item()), places=6)

        # evaluate_model must compute continuation-only perplexity AND full_perplexity for baseline_modern
        base = ModernBaselineLM(vocab_size=vocab, d_model=d, num_heads=h, d_ff=ff, num_layers=2, max_seq_len=64)
        base.eval()
        dl = DataLoader(TensorDataset(idx, targets), batch_size=4)
        ev = evaluate_model(base, dl, torch.device("cpu"), "baseline_modern", prompt_len=16)
        self.assertIn("perplexity", ev)
        self.assertIn("full_perplexity", ev)
        with torch.no_grad():
            logits_b, _ = base(idx, targets=targets)
            expected_ce = torch.nn.functional.cross_entropy(
                logits_b[:, 15:, :].reshape(-1, vocab), targets[:, 15:].reshape(-1), ignore_index=-1
            )
            expected_ppl = math.exp(float(expected_ce.item()))
        self.assertAlmostEqual(ev["perplexity"], expected_ppl, places=4)

    def test_multi_window_generation_and_controlled_intervention(self):
        vocab, d, h, ff, layers = 100, 64, 4, 128, 4
        m = TGLModern(vocab, d, h, ff, layers, max_seq_len=256, K=4, planner_layers=2, dropout=0.0)
        m.eval()
        with torch.no_grad():
            for blk in m.generator.layers:
                if blk.use_film:
                    blk.film_1.weight.normal_(0, 0.5)
                    blk.film_2.weight.normal_(0, 0.5)

        prompt = torch.randint(0, vocab, (1, 16))
        out, tel = m.generate(prompt, max_new_tokens=260, boundary_mode="fixed", chunk_size=16, greedy=True)
        self.assertEqual(out.shape, (1, 276))
        self.assertGreaterEqual(tel["num_planner_calls"], 4)
        self.assertGreaterEqual(len(tel["window_boundaries"][0]), 3)

        # Controlled shared-seed causal intervention: exact pre-swap identity, post-swap divergence
        prompt_b = torch.randint(0, vocab, (1, 16))
        G_B = m.encode_prompt_waypoints(prompt_b) + 2.0 * torch.randn(1, m.K, d)
        rng1 = torch.Generator().manual_seed(123)
        rng2 = torch.Generator().manual_seed(123)
        o1, _ = m.generate(prompt, max_new_tokens=64, boundary_mode="fixed", chunk_size=16, rng_generator=rng1)
        o2, _ = m.generate(
            prompt,
            max_new_tokens=64,
            boundary_mode="fixed",
            chunk_size=16,
            rng_generator=rng2,
            intervention_spec={"G_target": G_B, "swap_from_k": 2, "swap_to_k": 4},
        )
        swap_tok = 16 + 2 * 16  # prompt_len + 2 chunks
        self.assertTrue(torch.equal(o1[:, :swap_tok], o2[:, :swap_tok]), "Tokens before swap step must match bit-for-bit")
        self.assertFalse(torch.equal(o1[:, swap_tok:], o2[:, swap_tok:]), "Tokens after swap step should diverge")

    def test_pretrained_llm_adapter_offline(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from models.llm_tgl_adapter import PretrainedLLMTGLAdapter, _resolve_transformer_core

        cfg = Qwen2Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        base_llm = Qwen2ForCausalLM(cfg)

        # Verify nested PEFT-style wrapper unwrapping
        class _InnerMock(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.model = m

        class _PeftMock(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.base_model = _InnerMock(m)

        _, _, resolved_layers, _ = _resolve_transformer_core(_PeftMock(base_llm))
        self.assertIs(resolved_layers, base_llm.model.layers)

        adapter = PretrainedLLMTGLAdapter(
            base_model_name="offline-qwen2-tiny",
            K=4,
            planner_layers=1,
            keep_layers=2,
            freeze_backbone=True,
            use_lora=False,
            base_model_override=base_llm,
        )
        self.assertEqual(adapter.num_layers, 2)
        idx = torch.randint(0, 128, (2, 24))
        adapter.train()
        adapter.zero_grad()
        logits, G, b_logits, l_txt, l_fore, l_bnd = adapter(idx, prompt_len=8, targets=idx)
        self.assertEqual(logits.shape, (2, 24, 128))
        (l_txt + 0.1 * l_fore + 0.05 * l_bnd).backward()
        bb_grads = sum(p.grad.abs().sum().item() for p in adapter.backbone.parameters() if p.grad is not None)
        plan_grads = sum(p.grad.abs().sum().item() for p in adapter.planner.parameters() if p.grad is not None)
        self.assertEqual(bb_grads, 0.0)
        self.assertGreater(plan_grads, 0.0)

        out, tel = adapter.generate(idx[:, :8], max_new_tokens=20, boundary_mode="fixed", chunk_size=4, greedy=True)
        self.assertEqual(out.shape, (2, 28))
        self.assertGreaterEqual(tel["num_planner_calls"], 2)

        # Verify disable_tgl baseline mode (Full 28L / Pruned+LoRA apples-to-apples continuation loss)
        base_only = PretrainedLLMTGLAdapter(
            base_model_name="offline-qwen2-tiny",
            K=4,
            keep_layers=2,
            freeze_backbone=True,
            use_lora=False,
            disable_tgl=True,
            base_model_override=Qwen2ForCausalLM(cfg),
        )
        self.assertFalse(hasattr(base_only, "planner"))
        base_only.eval()
        with torch.no_grad():
            b_logits_o, _, _, b_lt, b_lf, b_lb = base_only(idx, prompt_len=8, targets=idx)
            exp_ce = torch.nn.functional.cross_entropy(b_logits_o[:, 7:, :].reshape(-1, 128), idx[:, 7:].reshape(-1))
        self.assertAlmostEqual(float(b_lt.item()), float(exp_ce.item()), places=5)
        self.assertEqual(float(b_lf.item()), 0.0)
        self.assertEqual(float(b_lb.item()), 0.0)

    def test_cli_train_and_eval_smoke_and_latex_refs(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        py = sys.executable
        with tempfile.TemporaryDirectory() as tmpdir:
            for mtype, extra in [
                ("baseline_modern", []),
                ("tgl_modern", ["--symbiosis_mode", "uncond_sg"]),
            ]:
                cmd = [
                    py, os.path.join(root, "train.py"),
                    "--model_type", mtype,
                    "--dataset", "shakespeare",
                    "--force_char_tokenizer",
                    "--d_model", "64",
                    "--num_heads", "4",
                    "--d_ff", "128",
                    "--num_layers", "2",
                    "--max_seq_len", "64",
                    "--prompt_len", "16",
                    "--K", "4",
                    "--planner_layers", "1",
                    "--batch_size", "4",
                    "--accumulate_steps", "1",
                    "--epochs", "1",
                    "--max_steps_per_epoch", "2",
                    "--num_workers", "0",
                    "--precision", "fp32",
                    "--checkpoint_dir", os.path.join(tmpdir, mtype),
                    "--metrics_file", os.path.join(tmpdir, f"metrics_{mtype}.json"),
                    "--eval_test",
                    "--restart_fresh",
                ] + extra
                subprocess.run(cmd, check=True, cwd=root)
                self.assertTrue(os.path.exists(os.path.join(tmpdir, f"metrics_{mtype}.json")))

            eval_out = os.path.join(tmpdir, "eval_smoke.json")
            eval_det = os.path.join(tmpdir, "eval_det.json")
            subprocess.run(
                [py, os.path.join(root, "eval_icml_suite.py"), "--smoke_test", "--out_json", eval_out, "--out_details", eval_det],
                check=True,
                cwd=root,
            )
            self.assertTrue(os.path.exists(eval_out))
            import json as _json
            with open(eval_out, "r", encoding="utf-8") as _f:
                orig_eval = _json.load(_f)
            orig_eval["E4_diagnostics"] = {"sentinel": True}
            with open(eval_out, "w", encoding="utf-8") as _f:
                _json.dump(orig_eval, _f)
            subprocess.run(
                [py, os.path.join(root, "eval_icml_suite.py"), "--e4_only", "--smoke_test", "--out_json", eval_out],
                check=True,
                cwd=root,
            )
            with open(eval_out, "r", encoding="utf-8") as _f:
                e4_updated = _json.load(_f)
            self.assertEqual(e4_updated["E1_efficiency"], orig_eval["E1_efficiency"])
            self.assertEqual(e4_updated["E2_long_context"], orig_eval["E2_long_context"])
            self.assertEqual(e4_updated["E3_steering_and_probing"], orig_eval["E3_steering_and_probing"])
            self.assertIn("zero_shot_corruption_ppl", e4_updated["E4_diagnostics"])
            subprocess.run([py, os.path.join(root, "train_llm_adapter.py"), "--help"], check=True, cwd=root, capture_output=True)
            subprocess.run(
                [py, os.path.join(root, "scripts", "generate_icml_figures.py"), "--results", eval_out, "--out_dir", tmpdir],
                check=True,
                cwd=root,
            )
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "icml_pareto_efficiency.pdf")))
            subprocess.run(
                [py, os.path.join(root, "scripts", "populate_paper_tables.py"), "--metrics_glob", os.path.join(tmpdir, "metrics_*.json"), "--eval_json", eval_out, "--out_tex", os.path.join(tmpdir, "snippet.tex")],
                check=True,
                cwd=root,
            )
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "snippet.tex")))
            subprocess.run(
                [py, os.path.join(root, "scripts", "run_icml_cloud_suite.py"), "--phase", "all", "--dry_run"],
                check=True,
                cwd=root,
            )

            # Verify explicit CLI flags override preset defaults cleanly inside tmpdir
            res_override = subprocess.run(
                [
                    py, os.path.join(root, "train.py"),
                    "--model_type", "tgl_modern",
                    "--preset", "82M_ablation_tgl",
                    "--d_model", "64",
                    "--num_heads", "4",
                    "--d_ff", "128",
                    "--num_layers", "2",
                    "--planner_layers", "1",
                    "--max_seq_len", "64",
                    "--K", "4",
                    "--prompt_len", "16",
                    "--dataset", "shakespeare",
                    "--force_char_tokenizer",
                    "--epochs", "1",
                    "--max_steps_per_epoch", "1",
                    "--num_workers", "0",
                    "--precision", "fp32",
                    "--checkpoint_dir", os.path.join(tmpdir, "ovr_ckpt"),
                    "--metrics_file", os.path.join(tmpdir, "ovr_metrics.json"),
                    "--restart_fresh",
                ],
                check=True,
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertIn("Applied preset '82M_ablation_tgl' (preserving explicit CLI overrides)", res_override.stdout)

        # Verify LaTeX refs & citations in paper/main.tex resolve cleanly (when run from repo root)
        tex_path = os.path.join(root, "paper", "main.tex")
        bib_path = os.path.join(root, "paper", "icml_references.bib")
        if os.path.exists(tex_path) and os.path.exists(bib_path):
            with open(tex_path, "r", encoding="utf-8") as f:
                tex = f.read()
            with open(bib_path, "r", encoding="utf-8") as f:
                bib = f.read()

            labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
            refs = set(re.findall(r"\\ref\{([^}]+)\}", tex))
            missing_refs = refs - labels
            self.assertEqual(missing_refs, set(), f"Unresolved LaTeX refs: {missing_refs}")

            bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
            cite_groups = re.findall(r"\\cite[pt]?\{([^}]+)\}", tex)
            cites = {c.strip() for grp in cite_groups for c in grp.split(",")}
            missing_cites = cites - bib_keys
            self.assertEqual(missing_cites, set(), f"Missing bib entries: {missing_cites}")
            self.assertNotIn("anonymous2026concurrent", tex)
            self.assertNotIn("anonymous2026concurrent", bib)
            for req_cite in ("wang2022language", "ji2021discodvt", "yang2022long"):
                self.assertIn(req_cite, cites)


if __name__ == "__main__":
    unittest.main()
