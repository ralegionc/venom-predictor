# 🐍 Venom Protein Function Predictor

Fine-tuned ESM-2 for multi-label classification of venom protein mechanisms.

## Quick Start

```bash
pip install -r requirements.txt

# 1. Download data
python scripts/download_data.py

# 2. Preprocess
python scripts/preprocess.py

# 3. Train
python training/train.py --config configs/esm2_650m.yaml

# 4. Evaluate  (works on Windows — glob expanded in Python)
python evaluation/evaluate.py --auto-checkpoint
# or with explicit path:
python evaluation/evaluate.py --checkpoint checkpoints/venom_20240101_120000/best_model.pt

# 5. Serve API
uvicorn inference.api:app --port 8000
```

## Bugs Fixed (v1.1)

| File | Bug | Fix |
|------|-----|-----|
| `scripts/download_data.py` | UniProt returned HTTP 400 — `taxonomy_id` and `go` are not valid REST v2 field names | Replaced with `organism_id`, `go_p`, `go_f`, `go_c` |
| `scripts/preprocess.py` | `NameError: name 'sys' is not defined` | Moved `import sys` above the `sys.path.insert()` call |
| `training/train.py` | `TypeError: unsupported operand type(s) for /: 'WindowsPath' and 'NoneType'` — `run_name: null` in YAML | Changed `config.get("run_name")` to `config.get("run_name") or f"venom_{timestamp}"` |
| `evaluation/evaluate.py` | `FileNotFoundError: checkpoints/*/best_model.pt` — PowerShell doesn't expand globs | Glob expanded inside Python with `glob.glob()`; added `--auto-checkpoint` flag |

## 17 Toxin Mechanism Labels

phospholipase · metalloprotease · serine_protease · three_finger_toxin ·
conotoxin · dendrotoxin · cytotoxin · neurotoxin_presynaptic ·
neurotoxin_postsynaptic · hemotoxin · myotoxin · antimicrobial_peptide ·
lectin · hyaluronidase · natriuretic_peptide · bradykinin_potentiating ·
ion_channel_blocker
