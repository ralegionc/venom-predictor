"""
models/esm2_classifier.py

ESM-2 fine-tuned for multi-label venom toxin mechanism classification.

Architecture options:
  1. Full fine-tune          — unfreeze all layers (needs >16GB GPU)
  2. Last-N layers           — freeze early layers, fine-tune last N
  3. LoRA                    — parameter-efficient adapter training
  4. Frozen ESM + MLP head   — fastest, weakest

The default is Last-N=6 layers which balances performance and cost.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import EsmModel, EsmConfig
from typing import Optional, Dict, Tuple, Literal
from peft import LoraConfig, get_peft_model, TaskType

from data.taxonomy import NUM_LABELS, LABEL_NAMES


# ── Classification Head ───────────────────────────────────────────────────────

class MultiLabelHead(nn.Module):
    """
    Two-layer MLP head on top of pooled ESM-2 representations.
    Uses LayerNorm + GELU + Dropout for stability.
    """

    def __init__(
        self,
        hidden_size: int,
        num_labels: int = NUM_LABELS,
        dropout: float = 0.1,
        intermediate_size: Optional[int] = None,
    ):
        super().__init__()
        intermediate = intermediate_size or hidden_size // 2

        self.norm = nn.LayerNorm(hidden_size)
        self.dense1 = nn.Linear(hidden_size, intermediate)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.dense2 = nn.Linear(intermediate, num_labels)

        # Initialize with small weights for stable training start
        nn.init.xavier_uniform_(self.dense1.weight, gain=0.1)
        nn.init.xavier_uniform_(self.dense2.weight, gain=0.1)
        nn.init.zeros_(self.dense1.bias)
        nn.init.zeros_(self.dense2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.dense1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.dense2(x)
        return x  # raw logits; apply sigmoid externally


# ── Pooling ───────────────────────────────────────────────────────────────────

def mean_pool(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean pool over non-padding tokens."""
    mask = attention_mask.unsqueeze(-1).float()
    sum_hidden = (hidden_states * mask).sum(dim=1)
    count = mask.sum(dim=1).clamp(min=1e-9)
    return sum_hidden / count


def cls_pool(hidden_states: torch.Tensor) -> torch.Tensor:
    """Return the CLS (first) token representation."""
    return hidden_states[:, 0]


def concat_pool(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    """Concatenate CLS + mean pool → 2× hidden_size."""
    cls = cls_pool(hidden_states)
    mean = mean_pool(hidden_states, attention_mask)
    return torch.cat([cls, mean], dim=-1)


# ── Main Model ────────────────────────────────────────────────────────────────

class ESM2VenomClassifier(nn.Module):
    """
    ESM-2 backbone + multi-label toxin mechanism classifier.

    Args:
        model_name:     HuggingFace model ID for ESM-2 variant
        num_labels:     Number of toxin mechanism classes
        pooling:        "mean" | "cls" | "concat"
        finetune_mode:  "full" | "last_n" | "lora" | "frozen"
        num_unfrozen_layers:  when finetune_mode="last_n"
        lora_r:         LoRA rank (when finetune_mode="lora")
        lora_alpha:     LoRA scaling factor
        dropout:        Dropout on classification head
    """

    ESM2_VARIANTS = {
        "small":   "facebook/esm2_t6_8M_UR50D",
        "medium":  "facebook/esm2_t12_35M_UR50D",
        "large":   "facebook/esm2_t30_150M_UR50D",
        "xlarge":  "facebook/esm2_t33_650M_UR50D",    # recommended baseline
        "xxlarge": "facebook/esm2_t36_3B_UR50D",      # needs multi-GPU
    }

    def __init__(
        self,
        model_name: str = "facebook/esm2_t33_650M_UR50D",
        num_labels: int = NUM_LABELS,
        pooling: Literal["mean", "cls", "concat"] = "mean",
        finetune_mode: Literal["full", "last_n", "lora", "frozen"] = "last_n",
        num_unfrozen_layers: int = 6,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        head_dropout: float = 0.1,
        head_intermediate_size: Optional[int] = None,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.pooling = pooling
        self.finetune_mode = finetune_mode
        self.label_names = LABEL_NAMES

        # ── Load ESM-2 backbone ──────────────────────────────────────────
        self.esm = EsmModel.from_pretrained(model_name, add_pooling_layer=False)
        hidden_size = self.esm.config.hidden_size

        # ── Apply fine-tuning strategy ───────────────────────────────────
        if finetune_mode == "frozen":
            self._freeze_all()

        elif finetune_mode == "last_n":
            self._freeze_all()
            self._unfreeze_last_n(num_unfrozen_layers)

        elif finetune_mode == "lora":
            self._freeze_all()
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=["query", "key", "value", "dense"],
                lora_dropout=lora_dropout,
                bias="none",
            )
            self.esm = get_peft_model(self.esm, lora_config)
            self.esm.print_trainable_parameters()

        elif finetune_mode == "full":
            pass  # all params trainable

        # ── Pooling-dependent head size ──────────────────────────────────
        head_input_size = hidden_size * 2 if pooling == "concat" else hidden_size

        # ── Classification head ──────────────────────────────────────────
        self.head = MultiLabelHead(
            hidden_size=head_input_size,
            num_labels=num_labels,
            dropout=head_dropout,
            intermediate_size=head_intermediate_size,
        )

    # ── Freeze helpers ───────────────────────────────────────────────────────

    def _freeze_all(self):
        for param in self.esm.parameters():
            param.requires_grad = False

    def _unfreeze_last_n(self, n: int):
        """Unfreeze the final N transformer layers + layer norm."""
        # Embeddings stay frozen; unfreeze last n encoder layers
        layers = self.esm.encoder.layer
        total = len(layers)
        for layer in layers[max(0, total - n):]:
            for param in layer.parameters():
                param.requires_grad = True
        # Always unfreeze final layer norm
        for param in self.esm.encoder.emb_layer_norm_after.parameters():
            param.requires_grad = True

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        pos_weight: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Returns:
            logits:  [batch, num_labels]
            loss:    scalar (only if labels provided)
            probs:   [batch, num_labels]  (sigmoid of logits)
        """
        outputs = self.esm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )
        hidden = outputs.last_hidden_state  # [B, L, H]

        # Pooling
        if self.pooling == "mean":
            pooled = mean_pool(hidden, attention_mask)
        elif self.pooling == "cls":
            pooled = cls_pool(hidden)
        elif self.pooling == "concat":
            pooled = concat_pool(hidden, attention_mask)
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        logits = self.head(pooled)  # [B, num_labels]
        probs = torch.sigmoid(logits)

        result = {"logits": logits, "probs": probs}

        if labels is not None:
            loss = self._compute_loss(logits, labels, pos_weight)
            result["loss"] = loss

        return result

    def _compute_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        pos_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Asymmetric Loss (ASL) is better than BCE for multi-label problems with
        label imbalance. Falls back to weighted BCE if ASL unavailable.
        """
        return asymmetric_loss(logits, labels)

    # ── Convenience ──────────────────────────────────────────────────────────

    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        threshold: float = 0.5,
    ) -> Dict:
        """Return probabilities and predicted labels above threshold."""
        self.eval()
        with torch.no_grad():
            out = self.forward(input_ids, attention_mask)
        probs = out["probs"]
        preds = (probs >= threshold).long()
        return {
            "probs": probs,
            "predictions": preds,
            "predicted_labels": [
                [self.label_names[j] for j in range(self.num_labels) if preds[i, j]]
                for i in range(len(probs))
            ],
        }

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}


# ── Asymmetric Loss (ASL) ─────────────────────────────────────────────────────

class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for multi-label classification.
    From: "Asymmetric Loss For Multi-Label Classification" (Ben-Baruch et al., 2021)
    https://arxiv.org/abs/2009.14119

    Key idea: apply different focusing strengths to positive/negative samples.
    Hard negatives are down-weighted more aggressively.
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,       # shift negative probs down by clip
        eps: float = 1e-8,
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        # Asymmetric clip: shift negative predictions
        if self.clip is not None and self.clip > 0:
            probs_neg = (probs - self.clip).clamp(min=0)
        else:
            probs_neg = probs

        # Positive and negative log-probs
        log_p_pos = torch.log(probs.clamp(min=self.eps))
        log_p_neg = torch.log((1.0 - probs_neg).clamp(min=self.eps))

        # Binary cross-entropy per sample/label
        loss = targets * log_p_pos + (1 - targets) * log_p_neg

        # Asymmetric focusing
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt = probs * targets + (1 - probs) * (1 - targets)
            focal = (
                targets * (1 - pt) ** self.gamma_pos
                + (1 - targets) * pt ** self.gamma_neg
            )
            loss = loss * focal

        return -loss.mean()


def asymmetric_loss(logits, targets, gamma_neg=4, gamma_pos=0, clip=0.05):
    return AsymmetricLoss(gamma_neg, gamma_pos, clip)(logits, targets)


# ── Factory ───────────────────────────────────────────────────────────────────

def build_model(config: dict) -> ESM2VenomClassifier:
    """Build model from a config dict (e.g. loaded from YAML)."""
    return ESM2VenomClassifier(
        model_name=config.get("model_name", "facebook/esm2_t33_650M_UR50D"),
        num_labels=config.get("num_labels", NUM_LABELS),
        pooling=config.get("pooling", "mean"),
        finetune_mode=config.get("finetune_mode", "last_n"),
        num_unfrozen_layers=config.get("num_unfrozen_layers", 6),
        lora_r=config.get("lora_r", 16),
        lora_alpha=config.get("lora_alpha", 32),
        lora_dropout=config.get("lora_dropout", 0.05),
        head_dropout=config.get("head_dropout", 0.1),
        head_intermediate_size=config.get("head_intermediate_size", None),
    )
