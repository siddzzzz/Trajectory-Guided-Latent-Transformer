import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np


def generate_all_figures(results_path: str, out_dir: str):
    with open(results_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Figure 2: Pareto Efficiency (KV-Cache & Throughput across 4 models)
    e1 = res.get("E1_efficiency", {})
    if e1:
        names = list(e1.keys())
        kv_mbs, tps_vals, labels = [], [], []
        for n in names:
            runs = e1[n].get("runs", {})
            if runs:
                first_key = sorted(runs.keys())[0]
                kv_mbs.append(runs[first_key]["kv_cache_fp16_mb"])
                tps_vals.append(runs[first_key]["tokens_per_sec_total"])
                labels.append(n)
        if kv_mbs:
            fig, ax = plt.subplots(figsize=(6.2, 4.2))
            colors = ["#4C72B0", "#DD8452", "#8172B3", "#55A868"]
            for i, lbl in enumerate(labels):
                ax.scatter(kv_mbs[i], tps_vals[i], s=140, color=colors[i % len(colors)], label=lbl, zorder=4)
                ax.annotate(lbl, (kv_mbs[i], tps_vals[i]), textcoords="offset points", xytext=(6, 6), fontsize=8)
            ax.set_xlabel("Generator KV Cache (MB, FP16)")
            ax.set_ylabel("Wall-Clock Throughput (tokens/s)")
            ax.set_title("KV-Cache vs. End-to-End Decoding Throughput")
            ax.legend(frameon=True, fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "icml_pareto_efficiency.pdf"), dpi=300)
            fig.savefig(os.path.join(out_dir, "icml_pareto_efficiency.png"), dpi=300)
            plt.close(fig)

    # Figure 3: Multi-Window Repetition & Coherence Trends
    e2 = res.get("E2_long_context", {}).get("models", {})
    if e2:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for mname, mdata in e2.items():
            ms = mdata.get("milestones", {})
            xs = sorted(int(k) for k in ms.keys())
            ys = [ms[str(k)]["rep4_mean"] for k in xs]
            lo = [ms[str(k)]["rep4_ci95"][0] for k in xs]
            hi = [ms[str(k)]["rep4_ci95"][1] for k in xs]
            ax.plot(xs, ys, marker="o", linewidth=2, label=mname)
            ax.fill_between(xs, lo, hi, alpha=0.15)
        ax.set_xlabel("Generated Sequence Length (Tokens)")
        ax.set_ylabel("Duplicate 4-Gram Repetition Rate (%)")
        ax.set_title("Long-Context Repetition Decay Across Planning Windows")
        ax.legend(frameon=True, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "icml_repetition_trends.pdf"), dpi=300)
        fig.savefig(os.path.join(out_dir, "icml_repetition_trends.png"), dpi=300)
        plt.close(fig)

    # Figure 4: Linear Probing & Controlled Steering
    e3 = res.get("E3_steering_and_probing", {})
    probes = e3.get("linear_probing", {})
    if probes:
        fig, ax = plt.subplots(figsize=(5.8, 4.0))
        keys = ["waypoints_G", "prompt_mean_embed", "shuffled_waypoints"]
        nice = ["TGL Waypoints G", "Prompt Mean Emb.", "Shuffled Waypoints"]
        vals = [probes[k]["topic_probe_acc_pct"] for k in keys if k in probes]
        used_nice = [nice[i] for i, k in enumerate(keys) if k in probes]
        bars = ax.bar(used_nice, vals, color=["#55A868", "#4C72B0", "#C44E52"][: len(vals)])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Held-Out Future Topic Probe Accuracy (%)")
        ax.set_title("Future-Segment Topic Predictability From Waypoints")
        ax.set_ylim(0, max(100.0, max(vals) + 12.0))
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "icml_probing_steering.pdf"), dpi=300)
        fig.savefig(os.path.join(out_dir, "icml_probing_steering.png"), dpi=300)
        plt.close(fig)

    print(f"Generated ICML figures in {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate publication figures from ICML eval results JSON")
    parser.add_argument("--results", type=str, default="icml_eval_results.json")
    parser.add_argument("--out_dir", type=str, default="paper/Figures")
    args = parser.parse_args()
    generate_all_figures(args.results, args.out_dir)


if __name__ == "__main__":
    main()
