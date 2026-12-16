import argparse
import glob
import json
import os
from typing import Any, Dict, List

import numpy as np


def summarize_checkpoint_metrics(metrics_glob: str) -> Dict[str, Any]:
    grouped: Dict[str, List[float]] = {}
    for path in glob.glob(metrics_glob, recursive=True):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for entry in data:
            if entry.get("epoch") == "test":
                key = f"{entry.get('preset') or entry.get('model_type')}__{entry.get('symbiosis_mode')}"
                grouped.setdefault(key, []).append(float(entry["test_perplexity"]))
    summary = {}
    for k, vals in grouped.items():
        summary[k] = {
            "n": len(vals),
            "mean_test_ppl": float(np.mean(vals)),
            "std_test_ppl": float(np.std(vals)),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Format ICML experimental JSONs into LaTeX table rows")
    parser.add_argument("--metrics_glob", type=str, default="checkpoints/icml/**/*.json")
    parser.add_argument("--eval_json", type=str, default="icml_eval_results.json")
    parser.add_argument("--out_tex", type=str, default="paper/generated_tables_snippet.tex")
    args = parser.parse_args()

    lines = ["% Auto-generated ICML LaTeX values from cloud training + eval_icml_suite.py\n"]
    ckpt_summary = summarize_checkpoint_metrics(args.metrics_glob)
    lines.append("% === Held-Out Test Perplexities (Mean +- Std across seeds) ===\n")
    for k, v in sorted(ckpt_summary.items()):
        lines.append(f"% {k} (n={v['n']}): ${v['mean_test_ppl']:.2f} \\pm {v['std_test_ppl']:.2f}$\n")

    if os.path.exists(args.eval_json):
        with open(args.eval_json, "r", encoding="utf-8") as f:
            ev = json.load(f)
        lines.append("\n% === E1 End-to-End Inference Summary ===\n")
        for mname, mdata in ev.get("E1_efficiency", {}).items():
            lines.append(f"% {mname}: MFLOPs/tok={mdata.get('mflops_per_tok', 0):.2f}\n")
            for rkey, rval in mdata.get("runs", {}).items():
                lines.append(
                    f"%   {rkey}: KV={rval.get('kv_cache_fp16_mb', 0):.2f}MB, "
                    f"TPS={rval.get('tokens_per_sec_total', 0):.2f}, "
                    f"VRAM={rval.get('peak_vram_gb', 0):.3f}GB, "
                    f"PlanPct={rval.get('planner_wall_pct', 0):.2f}%\n"
                )
        lines.append("\n% === E3 Steering & Probing Summary ===\n")
        e3 = ev.get("E3_steering_and_probing", {})
        if e3:
            lines.append(
                f"% Pre-Swap Identity={e3.get('controlled_pre_swap_exact_identity_pct', 0):.1f}%, "
                f"DeltaSim={e3.get('mean_directional_steering_shift', 0):.4f}, "
                f"p={e3.get('wilcoxon_p_value', 1.0):.4e}\n"
            )
            for pk, pv in e3.get("linear_probing", {}).items():
                lines.append(
                    f"%   Probe[{pk}]: TopicAcc={pv.get('topic_probe_acc_pct', 0):.1f}%, "
                    f"RidgeCos={pv.get('embedding_ridge_cos', 0):.4f}\n"
                )

    with open(args.out_tex, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Wrote formatted table values to {args.out_tex}")


if __name__ == "__main__":
    main()
