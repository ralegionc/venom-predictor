# Venom Protein Function Predictor: technical write-up

For a plain-language introduction, start with the [README](../README.md).

**Predicting what a toxin does from its sequence alone, by fine-tuning ESM-2 on
4,723 curated venom proteins across 17 mechanism classes.**

Venom is a pharmacological library that evolution has already screened. Individual
toxins have become approved drugs: captopril, the first ACE inhibitor, came from a
Brazilian pit viper peptide. Exenatide, for type 2 diabetes, came from Gila monster
saliva. Ziconotide, for severe chronic pain, is a cone snail conotoxin.

The bottleneck is not finding venom sequences. Sequencing is cheap and venomous
lineages are enormous, spanning snakes, cone snails, spiders, scorpions and
cnidarians. The bottleneck is knowing which of the hundreds of thousands of known
toxin sequences are worth the cost of an assay.

This model takes a raw amino acid sequence and predicts its mechanism, so that
screening can be pointed somewhere specific.

```
$ python scripts/preprocess.py

  proteins            4,723    across 508 organisms
  splits              3,777 train / 473 val / 473 test
  median length       82 residues    max 1,651
  labels              17 mechanism classes
  labels per protein  1.01 mean

  class support
    ion_channel_blocker      1,383      antimicrobial_peptide     191
    conotoxin                1,064      cytotoxin                 108
    three_finger_toxin         603      neurotoxin_presynaptic     50
    phospholipase              600      natriuretic_peptide        47
    serine_protease            246      myotoxin                   40
    metalloprotease            199      dendrotoxin                29
    lectin                     186      neurotoxin_postsynaptic    25
                                        bradykinin_potentiating    11
                                        hemotoxin                   0
                                        hyaluronidase               0
```

---

## Read the dataset before trusting any number it produces

Three things are wrong with this dataset, and all three are visible above.

**Two classes have no examples at all.** `hemotoxin` and `hyaluronidase` both have
a count of zero. The model has 17 output heads and can only ever learn 15 of them.
Those two are structurally impossible to predict and should be dropped from the
label space or backfilled, not left in to pad the class count.

**Five classes sit under 50 examples.** `bradykinin_potentiating` has 11,
`neurotoxin_postsynaptic` 25, `dendrotoxin` 29, `myotoxin` 40,
`natriuretic_peptide` 47. With a 10% test split, some of those contribute two or
three test instances. Any macro-averaged metric is dominated by classes whose
performance is estimated from a handful of examples, and per-class support belongs
next to any score quoted from this repository.

**It is multi-label in form and nearly single-label in practice.** The average
protein carries 1.0125 labels. The multi-label machinery is present and correct,
but almost nothing here exercises it, so per-label independence is largely
untested. Framing this as a multi-label problem is defensible for the biology,
where a single toxin genuinely can be both a phospholipase and a myotoxin, and it
is not what this data measures.

None of this makes the task uninteresting. It does mean a headline macro-F1 would
be misleading, and the roadmap below leads with fixing it rather than with
architecture changes.

**No evaluation results are committed.** `evaluation/results/` is empty and the
checkpoint directory `checkpoints/venom_20260706_204318/` contains no weights. The
pipeline runs end to end, and this README deliberately quotes no performance
numbers, because there are none to quote yet.

---

## What it predicts

Seventeen mechanism labels, describing how a toxin acts rather than which animal
produced it:

`ion_channel_blocker` · `phospholipase` · `metalloprotease` · `serine_protease` ·
`three_finger_toxin` · `conotoxin` · `dendrotoxin` · `cytotoxin` ·
`neurotoxin_presynaptic` · `neurotoxin_postsynaptic` · `hemotoxin` · `myotoxin` ·
`antimicrobial_peptide` · `lectin` · `hyaluronidase` · `natriuretic_peptide` ·
`bradykinin_potentiating`

Mechanism rather than taxonomy is the right target because convergent evolution is
rampant in venom. Unrelated lineages arrive at the same pharmacology repeatedly,
so a model keyed to mechanism generalises across clades in a way one keyed to
source organism does not.

## Model

ESM-2 (`facebook/esm2_t33_650M_UR50D`), a protein language model trained on
UniRef50, with a multi-label classification head over mean-pooled residue
embeddings.

Fine-tuning unfreezes the last 6 of 33 transformer blocks rather than the whole
network. That fits into roughly 24 GB and avoids overfitting 650M parameters to
3,777 training examples, which is the binding constraint here. `configs/` also
carries a 150M variant for smaller GPUs and a LoRA config for lower memory still.

## Architecture

```
   scripts/download_data.py     UniProt REST v2 toxin annotations
        |                       (ConoServer, ArachnoServer, VenomKB files are
        |                        present in data/raw but not yet merged)
        v
   scripts/preprocess.py        dedupe by sequence hash, build 17-dim label
        |                       vectors, stratified 80/10/10 split
        |                       -> data/processed/{train,val,test}.parquet
        v
   data/dataset.py              tokenisation, batching
   data/taxonomy.py             organism handling
        |
        v
   models/esm2_classifier.py    ESM-2 backbone + multi-label head
        |                       mean pooling, last-6-blocks unfrozen
        v
   training/train.py            fine-tuning loop, checkpointing to checkpoints/
        |
        v
   evaluation/evaluate.py       per-class and macro metrics
        |                       --auto-checkpoint resolves the latest run
        v
   inference/predict.py         batch prediction
   inference/api.py             FastAPI endpoint
```

## Running it

```bash
pip install -r requirements.txt

python scripts/download_data.py                        # fetch from UniProt
python scripts/preprocess.py                           # dedupe, split, label vectors
python training/train.py --config configs/esm2_650m.yaml
python evaluation/evaluate.py --auto-checkpoint
uvicorn inference.api:app --port 8000
```

`notebooks/eda_and_results.ipynb` holds the exploratory analysis.

## Layout

| Path | Contents |
|---|---|
| `data/raw/` | `uniprot_toxins.tsv`, plus unmerged ConoServer, ArachnoServer, VenomKB files |
| `data/processed/` | Train, validation and test parquet, plus `label_stats.json` |
| `models/esm2_classifier.py` | Backbone and multi-label head |
| `training/train.py` | Fine-tuning loop |
| `evaluation/evaluate.py` | Per-class and macro metrics |
| `inference/` | `predict.py` for batch use, `api.py` for serving |
| `configs/` | 150M, 650M and LoRA variants |

## Limitations

Sequence-only prediction cannot see structure, and toxin function is often
determined by disulfide topology rather than by primary sequence. Conotoxins in
particular are short, cysteine-rich, and defined by their disulfide framework.
ESM-2 embeddings encode structural information implicitly and imperfectly.

The processed dataset draws from UniProt only, despite three other raw sources
being present. Merging them would improve coverage on the sparse classes, which is
where the model is weakest.

Labels are derived from curator annotations, which are themselves partly inferred
from sequence similarity. There is a circularity risk: the model may be learning
to reproduce the homology search that produced its own labels.

## Roadmap

- Drop `hemotoxin` and `hyaluronidase` or backfill them, since 15 working heads
  described as 17 is misleading
- Merge ConoServer, ArachnoServer and VenomKB into the processed set, which is the
  cheapest available fix for the sparse classes
- Commit an evaluation run with per-class metrics and support counts alongside
- Hold out entire organisms rather than random sequences, to test whether the model
  generalises across clades or memorises families
- Report against a homology baseline (BLAST nearest neighbour), which is the
  benchmark that matters and the one this design risks merely reproducing

## Changelog

Fixes applied in v1.1, all reproducible on Windows with Python 3.13:

| File | Problem | Fix |
|---|---|---|
| `scripts/download_data.py` | UniProt returned HTTP 400; `taxonomy_id` and `go` are not valid field names in REST v2 | Replaced with `organism_id`, `go_p`, `go_f`, `go_c` |
| `scripts/preprocess.py` | `NameError: name 'sys' is not defined` | Moved `import sys` above the `sys.path.insert()` call |
| `training/train.py` | `TypeError` on `WindowsPath / NoneType` when `run_name: null` in YAML | `config.get("run_name") or f"venom_{timestamp}"` |
| `evaluation/evaluate.py` | `FileNotFoundError` on `checkpoints/*/best_model.pt`, since PowerShell does not expand globs | Glob expanded inside Python, plus an `--auto-checkpoint` flag |

## Data

UniProt toxin annotations, 4,723 proteins across 508 organisms. ConoServer,
ArachnoServer and VenomKB files are included in `data/raw/` for future merging.

## License

MIT. See [LICENSE](../LICENSE).
