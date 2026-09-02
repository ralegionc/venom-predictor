"""
training/train.py

Full training loop for ESM2VenomClassifier.

Features:
  - Mixed precision (bf16/fp16)
  - Gradient checkpointing (saves ~40% VRAM)
  - Layer-wise learning rate decay (LLRD)
  - Linear warmup + cosine LR schedule
  - Early stopping on val micro-F1
  - WandB + TensorBoard logging
  - Automatic checkpoint saving (best + last)
  - Label-threshold optimization on validation set

Usage:
  python training/train.py --config configs/esm2_650m.yaml
  python training/train.py --config configs/esm2_650m.yaml --wandb
"""

import os
import sys
import json
import logging
import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.dataset import VenomDataModule
from data.taxonomy import NUM_LABELS, LABEL_NAMES
from models.esm2_classifier import ESM2VenomClassifier, build_model

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)


# ── LR Schedule ───────────────────────────────────────────────────────────────

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * num_cycles * 2.0 * progress)))
    from torch.optim.lr_scheduler import LambdaLR
    return LambdaLR(optimizer, lr_lambda)


# ── Layer-wise LR Decay (LLRD) ─────────────────────────────────────────────

def get_optimizer_with_llrd(model, base_lr=1e-4, head_lr=5e-4, llrd=0.9, weight_decay=0.01):
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    param_groups = []

    head_params = list(model.head.named_parameters())
    param_groups += [
        {"params": [p for n, p in head_params if not any(nd in n for nd in no_decay)],
         "lr": head_lr, "weight_decay": weight_decay},
        {"params": [p for n, p in head_params if any(nd in n for nd in no_decay)],
         "lr": head_lr, "weight_decay": 0.0},
    ]

    try:
        layers = model.esm.encoder.layer
        num_layers = len(layers)
        for depth_from_bottom, layer in enumerate(layers):
            depth_from_top = num_layers - 1 - depth_from_bottom
            layer_lr = base_lr * (llrd ** depth_from_top)
            named = list(layer.named_parameters())
            param_groups += [
                {"params": [p for n, p in named
                            if p.requires_grad and not any(nd in n for nd in no_decay)],
                 "lr": layer_lr, "weight_decay": weight_decay},
                {"params": [p for n, p in named
                            if p.requires_grad and any(nd in n for nd in no_decay)],
                 "lr": layer_lr, "weight_decay": 0.0},
            ]
    except AttributeError:
        pass

    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    return AdamW(param_groups, eps=1e-8, betas=(0.9, 0.999))


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred_probs, threshold=0.5):
    y_pred = (y_pred_probs >= threshold).astype(int)
    metrics = {
        "micro_f1":    f1_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_f1":    f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_precision": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "micro_recall":    recall_score(y_true, y_pred, average="micro", zero_division=0),
        "hamming_loss": float(np.mean(y_true != y_pred)),
    }
    per_label_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    for i, name in enumerate(LABEL_NAMES):
        metrics[f"f1_{name}"] = float(per_label_f1[i])
    return metrics


def optimize_thresholds(y_true, y_pred_probs, thresholds=np.arange(0.1, 0.9, 0.05)):
    best_thresholds = np.full(y_pred_probs.shape[1], 0.5)
    for j in range(y_pred_probs.shape[1]):
        best_f1 = 0
        for t in thresholds:
            preds = (y_pred_probs[:, j] >= t).astype(int)
            f1 = f1_score(y_true[:, j], preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresholds[j] = t
    return best_thresholds


# ── Trainer ───────────────────────────────────────────────────────────────────

class Trainer:
    def __init__(self, config: dict):
        self.cfg = config
        self.device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

        # FIX: config has run_name: null → config.get() returns None → Path / None crashes.
        # Use `or` to fall back to a timestamp-based name when the value is None/falsy.
        self.run_name = config.get("run_name") or f"venom_{datetime.now():%Y%m%d_%H%M%S}"

        self.ckpt_dir = Path(config.get("checkpoint_dir", "checkpoints")) / self.run_name
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        log.info("Device: %s", self.device)
        log.info("Run name: %s", self.run_name)

        # ── Data ─────────────────────────────────────────────────────────
        self.dm = VenomDataModule.from_parquet(
            train_path=config["train_path"],
            val_path=config["val_path"],
            test_path=config.get("test_path"),
            model_name=config["model_name"],
            batch_size=config.get("batch_size", 16),
            max_length=config.get("max_length", 512),
            num_workers=config.get("num_workers", 4),
            use_weighted_sampler=config.get("use_weighted_sampler", True),
        )

        # ── Model ─────────────────────────────────────────────────────────
        self.model = build_model(config).to(self.device)
        param_counts = self.model.count_parameters()
        log.info("Parameters: total=%dM, trainable=%dM",
                 param_counts["total"] // 1_000_000,
                 param_counts["trainable"] // 1_000_000)

        if config.get("gradient_checkpointing", False):
            self.model.esm.gradient_checkpointing_enable()
            log.info("Gradient checkpointing enabled")

        # ── Optimizer + Scheduler ─────────────────────────────────────────
        steps_per_epoch = len(self.dm.train_loader)
        total_steps = steps_per_epoch * config.get("epochs", 10)
        warmup_steps = config.get("warmup_steps", int(total_steps * 0.06))

        self.optimizer = get_optimizer_with_llrd(
            self.model,
            base_lr=config.get("base_lr", 1e-4),
            head_lr=config.get("head_lr", 5e-4),
            llrd=config.get("llrd", 0.9),
            weight_decay=config.get("weight_decay", 0.01),
        )
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer, warmup_steps, total_steps
        )

        # ── Mixed precision ───────────────────────────────────────────────
        self.use_amp = config.get("use_amp", True) and self.device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)
        self.dtype = torch.bfloat16 if config.get("bf16", True) else torch.float16

        # ── Logging ───────────────────────────────────────────────────────
        self.writer = SummaryWriter(log_dir=str(self.ckpt_dir / "tb"))
        self.use_wandb = config.get("wandb", False)
        if self.use_wandb:
            import wandb
            wandb.init(
                project=config.get("wandb_project", "venom-toxin-predictor"),
                name=self.run_name,
                config=config,
            )

        # ── Early stopping ────────────────────────────────────────────────
        self.best_val_f1 = 0.0
        self.patience = config.get("patience", 5)
        self.patience_counter = 0

        # ── Gradient accumulation ─────────────────────────────────────────
        self.grad_accum_steps = config.get("grad_accum_steps", 1)

    # ── Train one epoch ──────────────────────────────────────────────────────

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n_batches = len(self.dm.train_loader)
        pbar = tqdm(self.dm.train_loader, desc=f"Epoch {epoch} train", leave=False)
        self.optimizer.zero_grad()

        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            with autocast(device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp):
                out = self.model(input_ids, attention_mask, labels)
                loss = out["loss"] / self.grad_accum_steps

            self.scaler.scale(loss).backward()

            if (step + 1) % self.grad_accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.grad_accum_steps
            pbar.set_postfix(loss=f"{loss.item() * self.grad_accum_steps:.4f}")

        return {"train_loss": total_loss / n_batches}

    # ── Validation ───────────────────────────────────────────────────────────

    @torch.no_grad()
    def validate(self, loader=None) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        self.model.eval()
        loader = loader or self.dm.val_loader
        total_loss = 0.0
        all_probs, all_labels = [], []

        for batch in tqdm(loader, desc="Validating", leave=False):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            with autocast(device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp):
                out = self.model(input_ids, attention_mask, labels)

            total_loss += out["loss"].item()
            all_probs.append(out["probs"].cpu().float().numpy())
            all_labels.append(labels.cpu().float().numpy())

        probs = np.concatenate(all_probs)
        labels_arr = np.concatenate(all_labels)
        metrics = compute_metrics(labels_arr, probs)
        metrics["val_loss"] = total_loss / len(loader)
        return metrics, probs, labels_arr

    # ── Full training ─────────────────────────────────────────────────────────

    def train(self):
        epochs = self.cfg.get("epochs", 10)
        log.info("Starting training for %d epochs", epochs)

        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(epoch)
            val_metrics, val_probs, val_labels = self.validate()

            log.info(
                "Epoch %d | loss=%.4f | val_loss=%.4f | micro_f1=%.4f | macro_f1=%.4f",
                epoch, train_metrics["train_loss"], val_metrics["val_loss"],
                val_metrics["micro_f1"], val_metrics["macro_f1"],
            )

            all_metrics = {**train_metrics, **val_metrics, "epoch": epoch}
            for k, v in all_metrics.items():
                if isinstance(v, float):
                    self.writer.add_scalar(k, v, epoch)
            if self.use_wandb:
                import wandb
                wandb.log(all_metrics)

            val_f1 = val_metrics["micro_f1"]
            is_best = val_f1 > self.best_val_f1
            self._save_checkpoint(epoch, val_metrics, is_best=is_best)

            if is_best:
                self.best_val_f1 = val_f1
                self.patience_counter = 0
                log.info("  ↑ New best micro-F1: %.4f", val_f1)
                best_thresholds = optimize_thresholds(val_labels, val_probs)
                np.save(self.ckpt_dir / "best_thresholds.npy", best_thresholds)
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    log.info("Early stopping after %d epochs", epoch)
                    break

        log.info("Training complete. Best val micro-F1: %.4f", self.best_val_f1)

        if hasattr(self.dm, "test_loader"):
            log.info("Evaluating on test set...")
            self._load_best_checkpoint()
            test_metrics, _, _ = self.validate(self.dm.test_loader)
            log.info("Test metrics: %s", json.dumps(
                {k: f"{v:.4f}" for k, v in test_metrics.items() if isinstance(v, float)},
                indent=2,
            ))
            with open(self.ckpt_dir / "test_metrics.json", "w") as f:
                json.dump(test_metrics, f, indent=2)

        self.writer.close()

    # ── Checkpoint helpers ────────────────────────────────────────────────────

    def _save_checkpoint(self, epoch, metrics, is_best=False):
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": metrics,
            "config": self.cfg,
        }
        torch.save(state, self.ckpt_dir / "last_checkpoint.pt")
        if is_best:
            torch.save(state, self.ckpt_dir / "best_model.pt")

    def _load_best_checkpoint(self):
        best_path = self.ckpt_dir / "best_model.pt"
        if best_path.exists():
            state = torch.load(best_path, map_location=self.device)
            self.model.load_state_dict(state["model_state_dict"])
            log.info("Loaded best checkpoint from epoch %d", state["epoch"])


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train ESM-2 venom toxin classifier")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.wandb:
        config["wandb"] = True
    if args.device:
        config["device"] = args.device

    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
