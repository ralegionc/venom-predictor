"""
data/dataset.py

PyTorch Dataset for venom protein sequences.
Handles tokenization via ESM-2 tokenizer, label encoding,
and class-weighted sampling for imbalanced label sets.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import EsmTokenizer
from typing import List, Dict, Optional, Tuple
from pathlib import Path

from .taxonomy import NUM_LABELS, LABEL_NAMES


class VenomProteinDataset(Dataset):
    """
    Dataset of venom protein sequences with multi-label mechanism annotations.

    Each item: {
        'input_ids':      LongTensor [seq_len]
        'attention_mask': LongTensor [seq_len]
        'labels':         FloatTensor [NUM_LABELS]
        'accession':      str
    }
    """

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: EsmTokenizer,
        max_length: int = 512,
        augment: bool = False,
        uncertain_weight: float = 0.0,   # weight for label_uncertain examples (0 = exclude)
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment

        # Optionally exclude or downweight uncertain labels
        if uncertain_weight == 0.0:
            df = df[~df["label_uncertain"]].copy()
        self.df = df.reset_index(drop=True)
        self.uncertain_weight = uncertain_weight

        # Pre-extract label matrix for fast access
        self.label_matrix = np.stack(self.df["label_vector"].values).astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        seq = row["sequence"]

        # Optional: random subsequence augmentation (for long proteins)
        if self.augment and len(seq) > self.max_length - 2:
            start = np.random.randint(0, len(seq) - (self.max_length - 2))
            seq = seq[start : start + self.max_length - 2]

        encoding = self.tokenizer(
            seq,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        labels = torch.from_numpy(self.label_matrix[idx])

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": labels,
            "accession": row.get("accession", ""),
        }

    # ── Collate fn ──────────────────────────────────────────────────────────

    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict:
        return {
            "input_ids": torch.stack([b["input_ids"] for b in batch]),
            "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
            "labels": torch.stack([b["labels"] for b in batch]),
            "accession": [b["accession"] for b in batch],
        }

    # ── Class weights (for loss) ─────────────────────────────────────────────

    def get_pos_weight(self) -> torch.Tensor:
        """
        Per-label positive weight for BCEWithLogitsLoss.
        pos_weight[i] = (N - n_pos[i]) / n_pos[i]
        """
        n_pos = self.label_matrix.sum(axis=0) + 1e-6   # smoothing
        n_neg = len(self) - n_pos
        pos_weight = torch.from_numpy(n_neg / n_pos).float()
        return pos_weight

    # ── Sampler for imbalanced data ──────────────────────────────────────────

    def get_weighted_sampler(self) -> WeightedRandomSampler:
        """
        Up-sample rare-class examples so the model sees them more often.
        Weight of example = max over its positive labels of (1 / label_freq).
        """
        label_freq = self.label_matrix.mean(axis=0) + 1e-6
        sample_weights = np.zeros(len(self))

        for i in range(len(self)):
            pos_labels = np.where(self.label_matrix[i] > 0)[0]
            if len(pos_labels) > 0:
                sample_weights[i] = (1.0 / label_freq[pos_labels]).max()
            else:
                sample_weights[i] = 0.1  # uncertain examples get low weight

        return WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).float(),
            num_samples=len(self),
            replacement=True,
        )


# ── DataModule ────────────────────────────────────────────────────────────────

class VenomDataModule:
    """
    Convenience wrapper that builds train/val/test DataLoaders.

    Usage:
        dm = VenomDataModule.from_parquet(
            train_path="data/processed/train.parquet",
            val_path="data/processed/val.parquet",
            test_path="data/processed/test.parquet",
            model_name="facebook/esm2_t33_650M_UR50D",
            batch_size=16,
        )
        for batch in dm.train_loader:
            ...
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: Optional[pd.DataFrame],
        tokenizer: EsmTokenizer,
        batch_size: int = 16,
        max_length: int = 512,
        num_workers: int = 4,
        use_weighted_sampler: bool = True,
    ):
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_ds = VenomProteinDataset(train_df, tokenizer, max_length, augment=True)
        self.val_ds = VenomProteinDataset(val_df, tokenizer, max_length, augment=False)
        self.test_ds = (
            VenomProteinDataset(test_df, tokenizer, max_length, augment=False)
            if test_df is not None
            else None
        )

        self.pos_weight = self.train_ds.get_pos_weight()

        sampler = self.train_ds.get_weighted_sampler() if use_weighted_sampler else None

        self.train_loader = DataLoader(
            self.train_ds,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=VenomProteinDataset.collate_fn,
            persistent_workers=(num_workers > 0),
        )
        self.val_loader = DataLoader(
            self.val_ds,
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=VenomProteinDataset.collate_fn,
        )
        if self.test_ds:
            self.test_loader = DataLoader(
                self.test_ds,
                batch_size=batch_size * 2,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                collate_fn=VenomProteinDataset.collate_fn,
            )

    @classmethod
    def from_parquet(
        cls,
        train_path: str,
        val_path: str,
        test_path: Optional[str],
        model_name: str = "facebook/esm2_t33_650M_UR50D",
        **kwargs,
    ) -> "VenomDataModule":
        tokenizer = EsmTokenizer.from_pretrained(model_name)
        train_df = pd.read_parquet(train_path)
        val_df = pd.read_parquet(val_path)
        test_df = pd.read_parquet(test_path) if test_path else None
        return cls(train_df, val_df, test_df, tokenizer, **kwargs)
