"""
inference/predict.py

Command-line prediction tool.

Usage:
  # Single sequence
  python inference/predict.py \\
    --checkpoint checkpoints/best_model.pt \\
    --sequence "MKTLLLTLVVVTIVCLDLGYTRKCR..."

  # FASTA file
  python inference/predict.py \\
    --checkpoint checkpoints/best_model.pt \\
    --fasta novel_proteins.fasta \\
    --output predictions.csv

  # Interactive mode
  python inference/predict.py --checkpoint checkpoints/best_model.pt --interactive
"""

import sys
import json
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from transformers import EsmTokenizer
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.taxonomy import TOXIN_MECHANISMS, LABEL_NAMES, LABEL_DISPLAY, NUM_LABELS
from models.esm2_classifier import ESM2VenomClassifier, build_model

logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)


# ── Load ──────────────────────────────────────────────────────────────────────

def load_model_and_tokenizer(
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[ESM2VenomClassifier, EsmTokenizer, dict, np.ndarray]:
    state = torch.load(checkpoint_path, map_location=device)
    config = state["config"]
    model = build_model(config)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()
    tokenizer = EsmTokenizer.from_pretrained(config["model_name"])

    thresh_path = Path(checkpoint_path).parent / "best_thresholds.npy"
    thresholds = np.load(thresh_path) if thresh_path.exists() else np.full(NUM_LABELS, 0.5)

    return model, tokenizer, config, thresholds


# ── FASTA reader ──────────────────────────────────────────────────────────────

def read_fasta(path: str) -> List[Tuple[str, str]]:
    """Returns list of (header, sequence) tuples."""
    records = []
    header, seq_parts = "", []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if header:
                    records.append((header, "".join(seq_parts)))
                header = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line.upper())
    if header:
        records.append((header, "".join(seq_parts)))
    return records


# ── Predict ───────────────────────────────────────────────────────────────────

def predict_sequences(
    sequences: List[str],
    model: ESM2VenomClassifier,
    tokenizer: EsmTokenizer,
    device: torch.device,
    thresholds: np.ndarray,
    batch_size: int = 32,
    max_length: int = 512,
) -> np.ndarray:
    all_probs = []
    for i in range(0, len(sequences), batch_size):
        batch_seqs = sequences[i : i + batch_size]
        enc = tokenizer(
            batch_seqs,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            out = model(
                enc["input_ids"].to(device),
                enc["attention_mask"].to(device),
            )
        all_probs.append(out["probs"].cpu().float().numpy())

    return np.concatenate(all_probs)


# ── Formatting ────────────────────────────────────────────────────────────────

def format_prediction(
    header: str,
    sequence: str,
    probs: np.ndarray,
    thresholds: np.ndarray,
    verbose: bool = True,
) -> str:
    lines = [
        f"\n{'='*70}",
        f"Protein: {header}",
        f"Length:  {len(sequence)} aa",
        f"{'─'*70}",
        f"{'Mechanism':<35} {'Prob':>6}  {'Label'}",
        f"{'─'*70}",
    ]

    sorted_idx = np.argsort(probs)[::-1]
    found_any = False
    for i in sorted_idx:
        mech = TOXIN_MECHANISMS[i]
        prob = probs[i]
        above = prob >= thresholds[i]
        if verbose or above:
            marker = "✓" if above else " "
            lines.append(f"  {marker} {mech.display_name:<33} {prob:>6.3f}")
            if above and mech.drug_examples:
                found_any = True
                lines.append(f"       └─ Drug examples: {', '.join(mech.drug_examples[:2])}")

    if not found_any and not verbose:
        lines.append("  No mechanisms predicted above threshold")

    lines.append("=" * 70)
    return "\n".join(lines)


def to_dataframe(
    headers: List[str],
    sequences: List[str],
    probs: np.ndarray,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for i, (hdr, seq) in enumerate(zip(headers, sequences)):
        predicted = [LABEL_NAMES[j] for j in range(NUM_LABELS) if probs[i, j] >= thresholds[j]]
        row = {
            "accession": hdr,
            "sequence_length": len(seq),
            "predicted_mechanisms": "|".join(predicted),
            "n_predicted": len(predicted),
        }
        for j, name in enumerate(LABEL_NAMES):
            row[f"prob_{name}"] = round(float(probs[i, j]), 4)
        rows.append(row)
    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Venom protein mechanism prediction")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--sequence", help="Single sequence string")
    parser.add_argument("--fasta", help="Input FASTA file")
    parser.add_argument("--output", help="Output CSV path (for FASTA mode)")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument("--verbose", action="store_true", help="Show all scores, not just predictions")
    parser.add_argument("--interactive", action="store_true", help="Interactive REPL mode")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, tokenizer, config, thresholds = load_model_and_tokenizer(args.checkpoint, device)

    if args.threshold is not None:
        thresholds = np.full(NUM_LABELS, args.threshold)

    max_length = config.get("max_length", 512)

    # ── Single sequence ───────────────────────────────────────────────────
    if args.sequence:
        seq = args.sequence.upper().strip()
        probs = predict_sequences([seq], model, tokenizer, device, thresholds, max_length=max_length)
        print(format_prediction("input", seq, probs[0], thresholds, args.verbose))

    # ── FASTA file ────────────────────────────────────────────────────────
    elif args.fasta:
        records = read_fasta(args.fasta)
        log.info("Processing %d sequences from %s", len(records), args.fasta)
        headers, seqs = zip(*records)
        probs = predict_sequences(list(seqs), model, tokenizer, device, thresholds,
                                  args.batch_size, max_length)

        if args.verbose:
            for i in range(min(10, len(records))):  # show first 10
                print(format_prediction(headers[i], seqs[i], probs[i], thresholds))

        df = to_dataframe(list(headers), list(seqs), probs, thresholds)
        output = args.output or Path(args.fasta).stem + "_predictions.csv"
        df.to_csv(output, index=False)
        log.info("Saved %d predictions → %s", len(df), output)

        # Summary
        n_with_preds = (df["n_predicted"] > 0).sum()
        log.info("Proteins with ≥1 prediction: %d/%d (%.1f%%)",
                 n_with_preds, len(df), 100 * n_with_preds / len(df))

    # ── Interactive REPL ──────────────────────────────────────────────────
    elif args.interactive:
        print("\n🐍 Venom Protein Mechanism Predictor — Interactive Mode")
        print("Type/paste a protein sequence and press Enter (or 'quit' to exit)\n")
        while True:
            try:
                seq = input("Sequence> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if seq.lower() in ("quit", "exit", "q"):
                break
            if not seq:
                continue
            seq = seq.upper().replace(" ", "")
            probs = predict_sequences([seq], model, tokenizer, device, thresholds,
                                      max_length=max_length)
            print(format_prediction("input", seq, probs[0], thresholds, True))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
