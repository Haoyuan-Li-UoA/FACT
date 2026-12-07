#!/usr/bin/env python3
"""Analyse lead-token attention weights and embeddings from a trained LeadSignificanceTransformer.

Usage:
  python analyze_lead_significance_attention.py \
      --emb-file ecg-signal-modeling/outputs/models/<tag>/test_embeddings.npz \
      --task af_prevalent

Outputs (all to the same directory as emb-file):
  attention_by_group.json   -- mean CLS→lead attention per label group
  attention_summary.png     -- bar chart of attention by lead and group
  umap_territory.png        -- UMAP of 12 lead tokens, coloured by territory
  umap_disease.png          -- UMAP of 12 lead tokens, coloured by disease label
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

TERRITORY_COLORS = {
    "inferior": "#e07b54",
    "lateral": "#5b9bd5",
    "anterior_septal": "#70ad47",
    "avr": "#ffc000",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--emb-file", required=True, help="Path to test_embeddings.npz produced by train_lead_significance_aware.py --export-embeddings")
    p.add_argument("--task-idx", type=int, default=0, help="Which task column to use for disease grouping (0 = first task)")
    p.add_argument("--no-umap", action="store_true", help="Skip UMAP (useful if umap-learn is not installed)")
    return p.parse_args()


def load_embeddings(path: str) -> dict:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def attention_analysis(data: dict, task_idx: int, out_dir: Path) -> None:
    """Compute and save mean CLS→lead attention for disease+ vs disease-."""
    attn = data["attention"]          # [N, n_tokens+1, n_tokens+1]
    y = data["y"][:, task_idx]        # [N]
    m = data["m"][:, task_idx]        # [N]
    lead_names = data["lead_names"].tolist()
    territory_per_lead = data["territory_per_lead"].tolist()

    # CLS→lead slice: attn[:, 0, 1:] has shape [N, n_leads]
    cls_to_lead = attn[:, 0, 1:]

    eligible = m > 0.5
    pos_mask = (y == 1) & eligible
    neg_mask = (y == 0) & eligible

    mean_pos = cls_to_lead[pos_mask].mean(axis=0) if pos_mask.sum() > 0 else np.zeros(len(lead_names))
    mean_neg = cls_to_lead[neg_mask].mean(axis=0) if neg_mask.sum() > 0 else np.zeros(len(lead_names))
    mean_all = cls_to_lead[eligible].mean(axis=0) if eligible.sum() > 0 else np.zeros(len(lead_names))

    result = {
        "n_pos": int(pos_mask.sum()),
        "n_neg": int(neg_mask.sum()),
        "leads": lead_names,
        "territory_per_lead": territory_per_lead,
        "mean_attention_disease_pos": mean_pos.tolist(),
        "mean_attention_disease_neg": mean_neg.tolist(),
        "mean_attention_all": mean_all.tolist(),
        "pos_vs_neg_ratio": (mean_pos / np.maximum(mean_neg, 1e-9)).tolist(),
    }
    out_path = out_dir / "attention_by_group.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Attention analysis saved to {out_path}")

    # Bar chart
    x = np.arange(len(lead_names))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    bars_pos = ax.bar(x - width / 2, mean_pos, width, label="Disease+", color="#d9534f", alpha=0.85)
    bars_neg = ax.bar(x + width / 2, mean_neg, width, label="Disease-", color="#5bc0de", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(lead_names, rotation=45, ha="right")
    ax.set_ylabel("Mean CLS→lead attention")
    ax.set_title("Lead attention: disease+ vs disease-")
    ax.legend()

    ax2 = axes[1]
    ratio = mean_pos / np.maximum(mean_neg, 1e-9)
    colors = [TERRITORY_COLORS.get(t, "#999") for t in territory_per_lead]
    ax2.bar(x, ratio, color=colors, alpha=0.85)
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(lead_names, rotation=45, ha="right")
    ax2.set_ylabel("Attention ratio (pos/neg)")
    ax2.set_title("Relative attention elevation in disease+")
    for terr, col in TERRITORY_COLORS.items():
        ax2.bar(0, 0, color=col, label=terr)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "attention_summary.png", dpi=150)
    plt.close(fig)
    print(f"Attention chart saved to {out_dir / 'attention_summary.png'}")


def umap_plots(data: dict, task_idx: int, out_dir: Path) -> None:
    try:
        import umap
    except ImportError:
        print("umap-learn not installed, skipping UMAP. Install with: pip install umap-learn")
        return

    lead_tokens = data["lead_tokens"]   # [N, n_leads, d]
    y = data["y"][:, task_idx]
    m = data["m"][:, task_idx]
    lead_names = data["lead_names"].tolist()
    territory_per_lead = data["territory_per_lead"].tolist()
    n, n_leads, d = lead_tokens.shape

    eligible = m > 0.5
    tokens_flat = lead_tokens[eligible]  # [N_elig, n_leads, d]
    y_elig = y[eligible]

    # Flatten all lead tokens into one matrix: [N_elig * n_leads, d]
    tokens_2d = tokens_flat.reshape(-1, d)

    print(f"Running UMAP on {tokens_2d.shape[0]} lead tokens (d={d})...")
    reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, random_state=42)
    emb2d = reducer.fit_transform(tokens_2d)   # [(N_elig * n_leads), 2]

    # Repeat labels to match flattened tokens
    territory_labels = np.tile(territory_per_lead, len(tokens_flat))   # [N_elig * n_leads]
    disease_labels = np.repeat(y_elig, n_leads)                        # [N_elig * n_leads]

    # Plot 1: coloured by territory
    fig, ax = plt.subplots(figsize=(8, 7))
    territories = list(TERRITORY_COLORS.keys())
    for terr in territories:
        mask = territory_labels == terr
        ax.scatter(emb2d[mask, 0], emb2d[mask, 1],
                   c=TERRITORY_COLORS[terr], label=terr, alpha=0.3, s=3, linewidths=0)
    ax.set_title("UMAP of lead token embeddings (coloured by territory)")
    ax.legend(markerscale=4, loc="best")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "umap_territory.png", dpi=150)
    plt.close(fig)
    print(f"Territory UMAP saved to {out_dir / 'umap_territory.png'}")

    # Plot 2: coloured by disease label
    fig, ax = plt.subplots(figsize=(8, 7))
    for label, color, name in [(0, "#aec6cf", "Disease-"), (1, "#d9534f", "Disease+")]:
        mask = disease_labels == label
        ax.scatter(emb2d[mask, 0], emb2d[mask, 1],
                   c=color, label=name, alpha=0.3, s=3, linewidths=0)
    ax.set_title("UMAP of lead token embeddings (coloured by disease label)")
    ax.legend(markerscale=4, loc="best")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "umap_disease.png", dpi=150)
    plt.close(fig)
    print(f"Disease UMAP saved to {out_dir / 'umap_disease.png'}")


def main() -> None:
    args = parse_args()
    emb_path = Path(args.emb_file)
    if not emb_path.is_absolute():
        emb_path = ROOT / emb_path
    out_dir = emb_path.parent

    print(f"Loading embeddings from {emb_path}")
    data = load_embeddings(str(emb_path))

    print(f"Shapes: cls={data['cls'].shape}, lead_tokens={data['lead_tokens'].shape}, attention={data['attention'].shape}")
    print(f"Task names: {data['task_names'].tolist()}")
    print(f"Leads: {data['lead_names'].tolist()}")
    print(f"Territories: {data['territory_per_lead'].tolist()}")

    attention_analysis(data, args.task_idx, out_dir)
    if not args.no_umap:
        umap_plots(data, args.task_idx, out_dir)


if __name__ == "__main__":
    main()
