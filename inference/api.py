"""
inference/api.py

FastAPI REST API for venom protein mechanism prediction.

Endpoints:
  POST /predict          — single sequence prediction
  POST /predict/batch    — batch predictions
  GET  /health           — health check
  GET  /labels           — list all label names and metadata
  GET  /model/info       — model info and parameter count

Usage:
  uvicorn inference.api:app --reload --port 8000

Example:
  curl -X POST http://localhost:8000/predict \\
    -H "Content-Type: application/json" \\
    -d '{"sequence": "MKTLLLTLVVVTIVCLDLGYTKCVKLYRFHILLLGRR", "threshold": 0.5}'
"""

import os
import sys
import logging
import time
from pathlib import Path
from typing import List, Optional, Dict

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from transformers import EsmTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.taxonomy import TOXIN_MECHANISMS, LABEL_NAMES, LABEL_DISPLAY, NUM_LABELS, ID_TO_MECHANISM
from models.esm2_classifier import ESM2VenomClassifier, build_model

log = logging.getLogger("uvicorn.error")

app = FastAPI(
    title="Venom Protein Mechanism Predictor",
    description=(
        "Multi-label classification of venom protein mechanisms using ESM-2. "
        "Given a protein sequence, predicts which toxin mechanisms it may employ "
        "(ion channel blocker, phospholipase, metalloprotease, etc.). "
        "Designed for drug discovery: many venom compounds become pharmaceuticals."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global state ──────────────────────────────────────────────────────────────

class ModelRegistry:
    model: Optional[ESM2VenomClassifier] = None
    tokenizer: Optional[EsmTokenizer] = None
    thresholds: Optional[np.ndarray] = None
    device: torch.device = torch.device("cpu")
    config: dict = {}
    load_time: float = 0.0
    n_predictions: int = 0

registry = ModelRegistry()


def load_model_from_env():
    """Load model on startup from environment variables."""
    checkpoint_path = os.environ.get("CHECKPOINT_PATH", "checkpoints/best_model.pt")
    device_str = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    thresholds_path = os.environ.get("THRESHOLDS_PATH", None)

    if not Path(checkpoint_path).exists():
        log.warning("Checkpoint not found at %s — API will return 503 until model is loaded", checkpoint_path)
        return

    t0 = time.time()
    device = torch.device(device_str)

    state = torch.load(checkpoint_path, map_location=device)
    config = state["config"]

    model = build_model(config)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()

    tokenizer = EsmTokenizer.from_pretrained(config["model_name"])

    if thresholds_path and Path(thresholds_path).exists():
        thresholds = np.load(thresholds_path)
    else:
        # Try alongside checkpoint
        thresh_path = Path(checkpoint_path).parent / "best_thresholds.npy"
        thresholds = np.load(thresh_path) if thresh_path.exists() else np.full(NUM_LABELS, 0.5)

    registry.model = model
    registry.tokenizer = tokenizer
    registry.thresholds = thresholds
    registry.device = device
    registry.config = config
    registry.load_time = time.time() - t0

    log.info("Model loaded in %.1fs on %s", registry.load_time, device)


@app.on_event("startup")
async def startup():
    load_model_from_env()


# ── Schemas ───────────────────────────────────────────────────────────────────

VALID_AA = set("ACDEFGHIKLMNPQRSTVWYBXZU")

class PredictRequest(BaseModel):
    sequence: str = Field(..., description="Amino acid sequence (single-letter IUPAC codes)")
    threshold: Optional[float] = Field(
        None,
        ge=0.0, le=1.0,
        description="Global decision threshold. Overrides per-label optimized thresholds.",
    )
    return_all_scores: bool = Field(
        False,
        description="If true, return probabilities for all labels, not just predicted ones",
    )

    @validator("sequence")
    def validate_sequence(cls, v):
        v = v.upper().strip().replace(" ", "").replace("\n", "")
        if len(v) < 10:
            raise ValueError("Sequence too short (min 10 AA)")
        if len(v) > 2000:
            raise ValueError("Sequence too long (max 2000 AA)")
        invalid = set(v) - VALID_AA
        if invalid:
            raise ValueError(f"Invalid amino acid characters: {invalid}")
        return v


class MechanismPrediction(BaseModel):
    name: str
    display_name: str
    probability: float
    above_threshold: bool
    drug_examples: List[str]
    target_systems: List[str]


class PredictResponse(BaseModel):
    sequence_length: int
    predicted_mechanisms: List[MechanismPrediction]
    all_scores: Optional[Dict[str, float]]
    inference_time_ms: float
    model_version: str
    drug_discovery_note: Optional[str]


class BatchPredictRequest(BaseModel):
    sequences: List[str] = Field(..., max_items=100)
    threshold: Optional[float] = None

    @validator("sequences", each_item=True)
    def validate_each(cls, v):
        return PredictRequest(sequence=v).sequence


class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]
    batch_size: int
    total_time_ms: float


# ── Core prediction ───────────────────────────────────────────────────────────

def _predict_sequences(
    sequences: List[str],
    threshold_override: Optional[float] = None,
) -> List[np.ndarray]:
    """Run model on a list of sequences; returns list of probability arrays."""
    if registry.model is None:
        raise HTTPException(503, "Model not loaded. Set CHECKPOINT_PATH env var.")

    thresholds = registry.thresholds.copy()
    if threshold_override is not None:
        thresholds = np.full(NUM_LABELS, threshold_override)

    encoding = registry.tokenizer(
        sequences,
        max_length=registry.config.get("max_length", 512),
        padding=True,
        truncation=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        out = registry.model(
            input_ids=encoding["input_ids"].to(registry.device),
            attention_mask=encoding["attention_mask"].to(registry.device),
        )

    probs = out["probs"].cpu().float().numpy()  # [N, NUM_LABELS]
    registry.n_predictions += len(sequences)
    return probs, thresholds


def _build_response(
    sequence: str,
    probs: np.ndarray,
    thresholds: np.ndarray,
    return_all_scores: bool,
    inference_time_ms: float,
) -> PredictResponse:
    predictions = []
    for i, mech in enumerate(TOXIN_MECHANISMS):
        if probs[i] >= thresholds[i] or return_all_scores:
            predictions.append(MechanismPrediction(
                name=mech.name,
                display_name=mech.display_name,
                probability=float(probs[i]),
                above_threshold=bool(probs[i] >= thresholds[i]),
                drug_examples=mech.drug_examples,
                target_systems=mech.target_systems,
            ))

    # Sort by probability descending
    predictions.sort(key=lambda p: p.probability, reverse=True)

    # Drug discovery note
    high_value = [p for p in predictions if p.above_threshold and p.drug_examples]
    drug_note = None
    if high_value:
        best = high_value[0]
        drug_note = (
            f"High-value drug discovery candidate: {best.display_name}. "
            f"Known drugs from this class: {', '.join(best.drug_examples[:2])}."
        )

    return PredictResponse(
        sequence_length=len(sequence),
        predicted_mechanisms=predictions,
        all_scores={LABEL_NAMES[i]: float(probs[i]) for i in range(NUM_LABELS)} if return_all_scores else None,
        inference_time_ms=round(inference_time_ms, 2),
        model_version=registry.config.get("model_name", "unknown"),
        drug_discovery_note=drug_note,
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok" if registry.model is not None else "no_model",
        "model_loaded": registry.model is not None,
        "device": str(registry.device),
        "n_predictions_served": registry.n_predictions,
        "model_load_time_s": round(registry.load_time, 2),
    }


@app.get("/labels")
async def list_labels():
    """Return all 17 toxin mechanism labels with metadata."""
    return {
        "n_labels": NUM_LABELS,
        "labels": [
            {
                "id": m.id,
                "name": m.name,
                "display_name": m.display_name,
                "description": m.description,
                "drug_examples": m.drug_examples,
                "target_systems": m.target_systems,
                "go_terms": m.go_terms,
            }
            for m in TOXIN_MECHANISMS
        ],
    }


@app.get("/model/info")
async def model_info():
    if registry.model is None:
        raise HTTPException(503, "Model not loaded")
    counts = registry.model.count_parameters()
    return {
        "model_name": registry.config.get("model_name"),
        "finetune_mode": registry.config.get("finetune_mode"),
        "pooling": registry.config.get("pooling"),
        "num_labels": NUM_LABELS,
        "parameters": counts,
        "thresholds": {LABEL_NAMES[i]: float(registry.thresholds[i]) for i in range(NUM_LABELS)},
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    t0 = time.time()
    probs_batch, thresholds = _predict_sequences([request.sequence], request.threshold)
    probs = probs_batch[0]
    elapsed = (time.time() - t0) * 1000
    return _build_response(request.sequence, probs, thresholds, request.return_all_scores, elapsed)


@app.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(request: BatchPredictRequest):
    t0 = time.time()
    probs_batch, thresholds = _predict_sequences(request.sequences, request.threshold)
    results = []
    for i, seq in enumerate(request.sequences):
        r = _build_response(seq, probs_batch[i], thresholds, False, 0.0)
        results.append(r)
    total_ms = (time.time() - t0) * 1000
    return BatchPredictResponse(
        results=results,
        batch_size=len(request.sequences),
        total_time_ms=round(total_ms, 2),
    )


# ── Admin endpoint to load model without restart ──────────────────────────────

class LoadModelRequest(BaseModel):
    checkpoint_path: str
    thresholds_path: Optional[str] = None
    device: str = "cuda"

@app.post("/admin/load_model")
async def load_model_endpoint(request: LoadModelRequest, background_tasks: BackgroundTasks):
    """Hot-load a new checkpoint without restarting the server."""
    def _load():
        os.environ["CHECKPOINT_PATH"] = request.checkpoint_path
        if request.thresholds_path:
            os.environ["THRESHOLDS_PATH"] = request.thresholds_path
        os.environ["DEVICE"] = request.device
        load_model_from_env()

    background_tasks.add_task(_load)
    return {"status": "loading", "checkpoint": request.checkpoint_path}
