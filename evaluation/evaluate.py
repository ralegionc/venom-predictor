"""
evaluation/evaluate.py

Full evaluation pipeline.

Usage:
  # Explicit path (always works):
  python evaluation/evaluate.py --checkpoint checkpoints/venom_20240101_120000/best_model.pt

  # Glob pattern (now works on Windows too — Python expands it):
  python evaluation/evaluate.py --checkpoint "checkpoints/*/best_model.pt"

  # Auto-find latest checkpoint:
  python evaluation/evaluate.py --auto-checkpoint
"""

import sys
import json
import logging
import argparse
import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    average_precision_score, label_ranking_average_precision_score,
    coverage_error, hamming_loss,
)
from transformers import EsmTokenizer
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.taxonomy import NUM_LABELS, LABEL_NAMES, LABEL_DISPLAY, ID_TO_MECHANISM, TOXIN_MECHANISMS
from data.dataset import VenomProteinDataset
from models.esm2_classifier import ESM2VenomClassifier, build_model

logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)


# ── Checkpoint resolution ─────────────────────────────────────────────────────

def resolve_checkpoint(pattern: str) -> str:
    """
    FIX: On Windows, PowerShell does NOT expand glob patterns like checkpoints/*/best_model.pt —
    the literal string is passed to Python. We resolve it here with glob.glob() so it works
    on all platforms.
    """
    # If it's already an exact file that exists, use it directly.
    if Path(pattern).is_file():
        return pattern

    # Try glob expansion
    matches = glob.glob(pattern, recursive=True)
    if not matches:
        raise FileNotFoundError(
            f"No checkpoint found matching pattern: {pattern!r}\n"
            "Tip: run with --auto-checkpoint to find the latest checkpoint automatically."
        )

    # If multiple matches, pick the most recently modified
    matches.sort(key=lambda p: Path(p).stat().st_mtime, reverse=True)
    if len(matches) > 1:
        log.info("Multiple checkpoints matched; using most recent: %s", matches[0])
    return matches[0]


def find_latest_checkpoint(checkpoint_dir: str = "checkpoints") -> str:
    """Find the best_model.pt with the highest validation F1 among all runs."""
    candidates = list(Path(checkpoint_dir).rglob("best_model.pt"))
    if not candidates:
        raise FileNotFoundError(f"No best_model.pt found under {checkpoint_dir}/")

    # Load each and pick best val micro_f1
    best_path, best_f1 = None, -1.0
    for p in candidates:
        try:
            state = torch.load(p, map_location="cpu")
            f1 = state.get("metrics", {}).get("micro_f1", 0.0)
            if f1 > best_f1:
                best_f1, best_path = f1, p
        except Exception:
            pass

    if best_path is None:
        raise FileNotFoundError("Could not load any checkpoint")

    log.info("Auto-selected checkpoint: %s  (val micro-F1=%.4f)", best_path, best_f1)
    return str(best_path)


# ── Load model ────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device) -> Tuple[ESM2VenomClassifier, dict]:
    state = torch.load(checkpoint_path, map_location=device)
    config = state["config"]
    model = build_model(config)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()
    log.info("Loaded model from epoch %d (val micro-F1: %.4f)",
             state["epoch"], state["metrics"].get("micro_f1", 0))
    return model, config


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model, df, tokenizer, batch_size=32, max_length=512, device=torch.device("cpu")
) -> Tuple[np.ndarray, np.ndarray]:
    dataset = VenomProteinDataset(df, tokenizer, max_length, augment=False, uncertain_weight=0.0)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=VenomProteinDataset.collate_fn, num_workers=0,
    )
    all_probs, all_labels = [], []
    for batch in tqdm(loader, desc="Inference"):
        out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        all_probs.append(out["probs"].cpu().float().numpy())
        all_labels.append(batch["labels"].float().numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


# ── Metrics ───────────────────────────────────────────────────────────────────

def full_metrics(y_true, y_prob, thresholds=None) -> Dict:
    if thresholds is None:
        thresholds = np.full(NUM_LABELS, 0.5)
    y_pred = (y_prob >= thresholds).astype(int)

    metrics = {
        "micro_f1":       float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1":       float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1":    float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall":   float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "hamming_loss":   float(hamming_loss(y_true, y_pred)),
        "lrap":           float(label_ranking_average_precision_score(y_true, y_prob)),
        "coverage_error": float(coverage_error(y_true, y_prob)),
        "macro_auroc":    float(roc_auc_score(y_true, y_prob, average="macro")),
        "micro_auroc":    float(roc_auc_score(y_true, y_prob, average="micro")),
        "macro_ap":       float(average_precision_score(y_true, y_prob, average="macro")),
    }

    per_f1   = f1_score(y_true, y_pred, average=None, zero_division=0)
    per_prec = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_rec  = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_ap   = average_precision_score(y_true, y_prob, average=None)
    per_auroc = []
    for j in range(NUM_LABELS):
        try:
            per_auroc.append(roc_auc_score(y_true[:, j], y_prob[:, j]))
        except ValueError:
            per_auroc.append(float("nan"))

    metrics["per_label"] = {}
    for i, name in enumerate(LABEL_NAMES):
        metrics["per_label"][name] = {
            "f1": float(per_f1[i]), "precision": float(per_prec[i]),
            "recall": float(per_rec[i]), "ap": float(per_ap[i]),
            "auroc": float(per_auroc[i]), "n_pos": int(y_true[:, i].sum()),
            "threshold": float(thresholds[i]),
        }

    return metrics


# ── Visualizations ────────────────────────────────────────────────────────────

def plot_per_label_f1(metrics, output_dir):
    labels = LABEL_DISPLAY
    f1s = [metrics["per_label"][n]["f1"] for n in LABEL_NAMES]
    aps = [metrics["per_label"][n]["ap"] for n in LABEL_NAMES]
    n_pos = [metrics["per_label"][n]["n_pos"] for n in LABEL_NAMES]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("Per-Class Performance", fontsize=14, fontweight="bold")

    ax = axes[0]
    colors = plt.cm.RdYlGn(np.array(f1s))
    bars = ax.barh(labels, f1s, color=colors)
    ax.axvline(x=metrics["micro_f1"], color="navy", linestyle="--",
               label=f"Micro-F1 = {metrics['micro_f1']:.3f}")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 Score")
    ax.set_title("F1 Score by Mechanism")
    ax.legend()
    for bar, val in zip(bars, f1s):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, f"{val:.2f}", va="center", fontsize=8)

    ax = axes[1]
    colors2 = plt.cm.RdYlGn(np.array(aps))
    bars2 = ax.barh(labels, aps, color=colors2)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Average Precision (AUPRC)")
    ax.set_title("Average Precision by Mechanism")
    for bar, val, n in zip(bars2, aps, n_pos):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.2f} (n={n})", va="center", fontsize=7)

    plt.tight_layout()
    plt.savefig(output_dir / "per_label_performance.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved per_label_performance.png")


def plot_threshold_sensitivity(y_true, y_prob, output_dir):
    thresholds = np.arange(0.1, 0.91, 0.05)
    micro_f1s, macro_f1s = [], []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        micro_f1s.append(f1_score(y_true, y_pred, average="micro", zero_division=0))
        macro_f1s.append(f1_score(y_true, y_pred, average="macro", zero_division=0))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, micro_f1s, "b-o", label="Micro-F1", markersize=4)
    ax.plot(thresholds, macro_f1s, "r-s", label="Macro-F1", markersize=4)
    best_idx = int(np.argmax(micro_f1s))
    ax.axvline(x=thresholds[best_idx], color="gray", linestyle="--",
               label=f"Best threshold = {thresholds[best_idx]:.2f}")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("F1 Score")
    ax.set_title("F1 vs. Decision Threshold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "threshold_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved threshold_sensitivity.png")


def plot_label_cooccurrence(y_true, output_dir):
    n = NUM_LABELS
    cooc = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            both  = ((y_true[:, i] == 1) & (y_true[:, j] == 1)).sum()
            either = ((y_true[:, i] == 1) | (y_true[:, j] == 1)).sum()
            cooc[i, j] = both / max(either, 1)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cooc, xticklabels=LABEL_DISPLAY, yticklabels=LABEL_DISPLAY,
                cmap="Blues", annot=True, fmt=".2f", ax=ax, square=True, linewidths=0.5)
    ax.set_title("Label Co-occurrence (Jaccard Similarity)")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(output_dir / "label_cooccurrence.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved label_cooccurrence.png")


def plot_embedding_umap(model, df, tokenizer, y_true, device, output_dir, max_samples=2000):
    try:
        import umap
    except ImportError:
        log.warning("umap-learn not installed — skipping UMAP plot")
        return

    if len(df) > max_samples:
        idx = np.random.choice(len(df), max_samples, replace=False)
        df_sub = df.iloc[idx].reset_index(drop=True)
        y_sub = y_true[idx]
    else:
        df_sub = df.reset_index(drop=True)
        y_sub = y_true

    dataset = VenomProteinDataset(df_sub, tokenizer, 512, augment=False, uncertain_weight=0.0)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32,
                                          collate_fn=VenomProteinDataset.collate_fn, num_workers=0)
    embeddings = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting embeddings"):
            out = model.esm(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            from models.esm2_classifier import mean_pool
            pooled = mean_pool(out.last_hidden_state, batch["attention_mask"].to(device))
            embeddings.append(pooled.cpu().float().numpy())
    embeddings = np.concatenate(embeddings)

    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    coords = reducer.fit_transform(embeddings)

    primary_labels = np.argmax(y_sub, axis=1)
    mask_no_label = y_sub.sum(axis=1) == 0
    primary_labels[mask_no_label] = -1

    palette = plt.cm.tab20(np.linspace(0, 1, NUM_LABELS))
    fig, ax = plt.subplots(figsize=(14, 10))
    for i, name in enumerate(LABEL_DISPLAY):
        mask = primary_labels == i
        if mask.sum() > 0:
            ax.scatter(coords[mask, 0], coords[mask, 1], c=[palette[i]], label=name, s=10, alpha=0.7)
    if mask_no_label.sum() > 0:
        ax.scatter(coords[mask_no_label, 0], coords[mask_no_label, 1],
                   c="lightgray", label="unlabeled", s=5, alpha=0.3)

    ax.legend(loc="best", fontsize=7, markerscale=2, ncol=2)
    ax.set_title(f"UMAP of ESM-2 Embeddings (n={len(df_sub)})")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "umap_embeddings.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved umap_embeddings.png")


# ── Drug Discovery Report ─────────────────────────────────────────────────────

def drug_discovery_report(df, y_prob, thresholds, output_dir, top_n=20):
    DRUG_RELEVANT = ["ion_channel_blocker", "bradykinin_potentiating",
                     "natriuretic_peptide", "serine_protease", "conotoxin", "metalloprotease"]
    drug_ids = [i for i, n in enumerate(LABEL_NAMES) if n in DRUG_RELEVANT]

    scores = []
    for i in range(len(df)):
        drug_probs = y_prob[i, drug_ids]
        pred_labels = [LABEL_NAMES[j] for j in range(NUM_LABELS) if y_prob[i, j] >= thresholds[j]]
        scores.append({
            "accession": df.iloc[i].get("accession", ""),
            "protein_name": df.iloc[i].get("protein_name", ""),
            "organism": df.iloc[i].get("organism_name", ""),
            "sequence_length": len(df.iloc[i]["sequence"]),
            "drug_relevance_score": float(drug_probs.max()),
            "predicted_mechanisms": ", ".join(pred_labels) if pred_labels else "none",
            "n_mechanisms": len(pred_labels),
        })

    report_df = (
        pd.DataFrame(scores)
        .sort_values("drug_relevance_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    report_path = output_dir / "drug_discovery_candidates.csv"
    report_df.to_csv(report_path, index=False)
    log.info("Drug discovery report → %s", report_path)
    return report_df


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None,
                        help="Path or glob pattern to checkpoint file, e.g. checkpoints/*/best_model.pt")
    parser.add_argument("--auto-checkpoint", action="store_true",
                        help="Auto-find the best checkpoint under checkpoints/")
    parser.add_argument("--checkpoint-dir", default="checkpoints",
                        help="Base dir for --auto-checkpoint")
    parser.add_argument("--test-data", default="data/processed/test.parquet")
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--thresholds", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-umap", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Resolve checkpoint ────────────────────────────────────────────────
    if args.auto_checkpoint:
        checkpoint_path = find_latest_checkpoint(args.checkpoint_dir)
    elif args.checkpoint:
        # FIX: expand glob on Windows (PowerShell doesn't glob-expand arguments)
        checkpoint_path = resolve_checkpoint(args.checkpoint)
    else:
        parser.error("Provide --checkpoint or --auto-checkpoint")

    model, config = load_model(checkpoint_path, device)
    tokenizer = EsmTokenizer.from_pretrained(config["model_name"])

    # ── Load data ─────────────────────────────────────────────────────────
    df = pd.read_parquet(args.test_data)
    df = df[~df["label_uncertain"]].reset_index(drop=True)
    log.info("Test proteins: %d", len(df))

    # ── Thresholds ────────────────────────────────────────────────────────
    if args.thresholds:
        thresholds = np.load(args.thresholds)
    else:
        thresh_path = Path(checkpoint_path).parent / "best_thresholds.npy"
        thresholds = np.load(thresh_path) if thresh_path.exists() else np.full(NUM_LABELS, 0.5)
    log.info("Thresholds: %s", thresholds.round(2))

    # ── Inference ─────────────────────────────────────────────────────────
    y_prob, y_true = run_inference(model, df, tokenizer, args.batch_size,
                                   config.get("max_length", 512), device)

    # ── Metrics ───────────────────────────────────────────────────────────
    metrics = full_metrics(y_true, y_prob, thresholds)
    log.info("\n=== Evaluation Results ===")
    for k in ["micro_f1", "macro_f1", "weighted_f1", "micro_auroc",
              "macro_auroc", "lrap", "hamming_loss", "coverage_error"]:
        log.info("  %-25s  %.4f", k, metrics[k])

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Plots ─────────────────────────────────────────────────────────────
    plot_per_label_f1(metrics, output_dir)
    plot_threshold_sensitivity(y_true, y_prob, output_dir)
    plot_label_cooccurrence(y_true, output_dir)
    if not args.no_umap:
        plot_embedding_umap(model, df, tokenizer, y_true, device, output_dir)

    drug_discovery_report(df, y_prob, thresholds, output_dir)
    log.info("\nAll results saved to: %s", output_dir)


if __name__ == "__main__":
    main()
