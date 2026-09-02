"""
scripts/preprocess.py

Parse raw downloads → clean, deduplicated dataset with multi-label vectors.

Label Assignment Strategy (priority order):
  1. UniProt keyword codes (KW-XXXX)
  2. UniProt GO terms (go_p / go_f / go_c columns)
  3. Name-based regex heuristics (protein_name field)

Output:
  data/processed/dataset.parquet      ← full dataset
  data/processed/train.parquet
  data/processed/val.parquet
  data/processed/test.parquet
  data/processed/label_stats.json
"""

# FIX: sys was used before being imported (NameError on Windows).
# All stdlib imports must be at the top.
import re
import sys
import json
import logging
import hashlib
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional, Dict
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.taxonomy import (
    TOXIN_MECHANISMS, LABEL_NAMES, NUM_LABELS,
    UNIPROT_KW_TO_LABELS, NAME_TO_ID
)

logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ── Name-based regex rules ────────────────────────────────────────────────────

NAME_RULES: List[tuple] = [
    (re.compile(r"phospholipase|pla2|svpla", re.I), "phospholipase"),
    (re.compile(r"metalloprotease|svmp|adamalysin|hemorrhagic", re.I), "metalloprotease"),
    (re.compile(r"serine protease|thrombin-like|kallikrein|batroxobin|ancrod", re.I), "serine_protease"),
    (re.compile(r"three.finger|3ftx|cytotoxin|cardiotoxin(?! PLA2)", re.I), "three_finger_toxin"),
    (re.compile(r"conotoxin|conus|conopeptide", re.I), "conotoxin"),
    (re.compile(r"dendrotoxin|kunitz.*toxin|mamba.*kunitz", re.I), "dendrotoxin"),
    (re.compile(r"cytotoxin|cardiotoxin", re.I), "cytotoxin"),
    (re.compile(r"beta.bungarotoxin|notexin|textilotoxin|crotoxin", re.I), "neurotoxin_presynaptic"),
    (re.compile(r"alpha.neurotoxin|alpha.bungarotoxin|long.chain.*toxin|short.chain.*toxin", re.I), "neurotoxin_postsynaptic"),
    (re.compile(r"hemolysin|hemotoxin|lecithinase", re.I), "hemotoxin"),
    (re.compile(r"myotoxin|crotamine", re.I), "myotoxin"),
    (re.compile(r"antimicrobial|dermaseptin|magainin|defensin.*venom|bombinin", re.I), "antimicrobial_peptide"),
    (re.compile(r"c-type lectin|snaclec|galactose.binding|convulxin", re.I), "lectin"),
    (re.compile(r"hyaluronidase|spreading factor", re.I), "hyaluronidase"),
    (re.compile(r"natriuretic|dnp|anp.*venom|bnp.*venom", re.I), "natriuretic_peptide"),
    (re.compile(r"bradykinin.potentiat|bpp|ace.inhibit.*venom", re.I), "bradykinin_potentiating"),
    (re.compile(r"channel.*block|block.*channel|toxin.*nav|toxin.*kv|toxin.*cav|omega.toxin|mu.toxin|kappa.toxin|charybdo|apamin|iberiotoxin", re.I), "ion_channel_blocker"),
]

# ── GO term → label ───────────────────────────────────────────────────────────

GO_RULES: Dict[str, str] = {
    "GO:0004623": "phospholipase",
    "GO:0047498": "phospholipase",
    "GO:0004222": "metalloprotease",
    "GO:0008270": "metalloprotease",
    "GO:0004252": "serine_protease",
    "GO:0030550": "three_finger_toxin",
    "GO:0099106": "ion_channel_blocker",
    "GO:0008200": "ion_channel_blocker",
    "GO:0004415": "hyaluronidase",
    "GO:0042742": "antimicrobial_peptide",
    "GO:0001996": "natriuretic_peptide",
    "GO:0002027": "natriuretic_peptide",
    "GO:0002003": "bradykinin_potentiating",
    "GO:0030246": "lectin",
    "GO:0097553": "hemotoxin",
    "GO:0019835": "cytotoxin",
    "GO:0044162": "cytotoxin",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

def is_valid_sequence(seq: str, min_len: int = 10, max_len: int = 2000) -> bool:
    if not seq or not isinstance(seq, str):
        return False
    seq = seq.upper().strip()
    if not (min_len <= len(seq) <= max_len):
        return False
    invalid = sum(1 for c in seq if c not in VALID_AA and c not in "XBZU")
    if invalid > 0:
        return False
    ambiguous = sum(1 for c in seq if c in "XBZU")
    return ambiguous / len(seq) <= 0.05


def clean_sequence(seq: str) -> str:
    return seq.upper().strip().replace(" ", "").replace("\n", "")


def seq_hash(seq: str) -> str:
    return hashlib.md5(seq.encode()).hexdigest()[:12]


def assign_labels(
    protein_name: str,
    keywords_str: str,
    go_str: str,
) -> np.ndarray:
    """Return binary label vector of length NUM_LABELS."""
    labels = np.zeros(NUM_LABELS, dtype=np.float32)

    # 1. UniProt keywords
    for kw in re.findall(r"KW-\d+", keywords_str or ""):
        for lid in UNIPROT_KW_TO_LABELS.get(kw, []):
            labels[lid] = 1.0

    # 2. GO terms (now spread across go_p, go_f, go_c columns, merged into one string)
    for go in re.findall(r"GO:\d+", go_str or ""):
        label_name = GO_RULES.get(go)
        if label_name and label_name in NAME_TO_ID:
            labels[NAME_TO_ID[label_name]] = 1.0

    # 3. Name-based rules
    text = protein_name or ""
    for pattern, label_name in NAME_RULES:
        if pattern.search(text):
            if label_name in NAME_TO_ID:
                labels[NAME_TO_ID[label_name]] = 1.0

    return labels


# ── UniProt parser ────────────────────────────────────────────────────────────

def parse_uniprot(path: Path) -> pd.DataFrame:
    log.info("Parsing UniProt: %s", path)
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    log.info("  Raw rows: %d", len(df))

    # Normalize column names
    df.columns = [c.lower().replace(" ", "_").replace("[", "").replace("]", "") for c in df.columns]

    rename = {
        "entry": "accession",
        "entry_name": "entry_id",
        "protein_names": "protein_name",
        "organism": "organism_name",
        "organism_(id)": "taxonomy_id",
        "organism_id": "taxonomy_id",
        "sequence": "sequence",
        "keywords": "keywords",
        "keyword": "keywords",
        # GO columns — merge all three into go_terms in assign step
        "gene_ontology_(biological_process)": "go_p",
        "gene_ontology_(molecular_function)": "go_f",
        "gene_ontology_(cellular_component)": "go_c",
        "function_cc": "function",
        "function_[cc]": "function",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # Merge all three GO columns into one string for label assignment
    go_cols = [c for c in ["go_p", "go_f", "go_c"] if c in df.columns]
    df["go_terms"] = df[go_cols].apply(lambda row: " ".join(row.values.astype(str)), axis=1) if go_cols else ""

    for col in ["accession", "protein_name", "sequence", "keywords", "go_terms", "organism_name"]:
        if col not in df.columns:
            df[col] = ""

    df["sequence"] = df["sequence"].apply(clean_sequence)
    df = df[df["sequence"].apply(is_valid_sequence)].copy()
    log.info("  After sequence filter: %d", len(df))

    tqdm.pandas(desc="Assigning labels")
    df["label_vector"] = df.progress_apply(
        lambda r: assign_labels(r["protein_name"], r.get("keywords", ""), r.get("go_terms", "")),
        axis=1,
    )

    df["n_labels"] = df["label_vector"].apply(np.sum)
    df["label_uncertain"] = df["n_labels"] == 0
    df["source"] = "uniprot"
    df["seq_hash"] = df["sequence"].apply(seq_hash)

    return df[["accession", "protein_name", "organism_name", "sequence",
               "seq_hash", "label_vector", "n_labels", "label_uncertain", "source"]]


# ── VenomKB parser ────────────────────────────────────────────────────────────

def parse_venomkb(path: Path) -> pd.DataFrame:
    log.info("Parsing VenomKB: %s", path)
    with open(path) as f:
        data = json.load(f)

    if not data:
        log.warning("VenomKB file is empty")
        return pd.DataFrame()

    rows = []
    for protein in data:
        seq = protein.get("sequence", {})
        aa_seq = seq.get("sequence_data", "") if isinstance(seq, dict) else str(seq or "")
        aa_seq = clean_sequence(aa_seq)
        if not is_valid_sequence(aa_seq):
            continue

        name = protein.get("name", "")
        labels = assign_labels(name, keywords_str="", go_str="")

        rows.append({
            "accession": protein.get("venomkb_id", ""),
            "protein_name": name,
            "organism_name": protein.get("venom_origin_organism", {}).get("name", ""),
            "sequence": aa_seq,
            "seq_hash": seq_hash(aa_seq),
            "label_vector": labels,
            "n_labels": float(labels.sum()),
            "label_uncertain": labels.sum() == 0,
            "source": "venomkb",
        })

    df = pd.DataFrame(rows)
    log.info("VenomKB: %d valid proteins", len(df))
    return df


# ── ConoServer parser ─────────────────────────────────────────────────────────

def parse_conoserver(path: Path) -> pd.DataFrame:
    log.info("Parsing ConoServer: %s", path)
    text = path.read_text()
    if not text.strip():
        return pd.DataFrame()

    rows = []
    current_header = ""
    current_seq = []

    for line in text.splitlines():
        if line.startswith(">"):
            if current_header and current_seq:
                seq = clean_sequence("".join(current_seq))
                labels = np.zeros(NUM_LABELS, dtype=np.float32)
                labels[NAME_TO_ID["conotoxin"]] = 1.0
                if any(tok in current_header.upper() for tok in ["OMEGA", "MU", "KAPPA", "DELTA"]):
                    labels[NAME_TO_ID["ion_channel_blocker"]] = 1.0

                if is_valid_sequence(seq, min_len=8):
                    rows.append({
                        "accession": current_header.split("|")[0].lstrip(">").strip(),
                        "protein_name": current_header,
                        "organism_name": "Conus sp.",
                        "sequence": seq,
                        "seq_hash": seq_hash(seq),
                        "label_vector": labels,
                        "n_labels": float(labels.sum()),
                        "label_uncertain": False,
                        "source": "conoserver",
                    })
            current_header = line
            current_seq = []
        else:
            current_seq.append(line.strip())

    df = pd.DataFrame(rows)
    log.info("ConoServer: %d conotoxins", len(df))
    return df


# ── Deduplication ─────────────────────────────────────────────────────────────

def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset="seq_hash", keep="first")
    after = len(df)
    log.info("Deduplication: %d → %d (removed %d exact duplicates)", before, after, before - after)
    return df


# ── Split ─────────────────────────────────────────────────────────────────────

def stratified_split(
    df: pd.DataFrame,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> tuple:
    try:
        from skmultilearn.model_selection import iterative_train_test_split
        label_matrix = np.stack(df["label_vector"].values)
        idx = np.arange(len(df))

        idx_trainval, _, idx_test, _ = iterative_train_test_split(
            idx.reshape(-1, 1), label_matrix, test_size=test_frac,
        )
        idx_trainval = idx_trainval.ravel()
        idx_test = idx_test.ravel()

        label_trainval = np.stack(df.iloc[idx_trainval]["label_vector"].values)
        idx_train_local, _, idx_val_local, _ = iterative_train_test_split(
            np.arange(len(idx_trainval)).reshape(-1, 1),
            label_trainval,
            test_size=val_frac / (1 - test_frac),
        )
        idx_train = idx_trainval[idx_train_local.ravel()]
        idx_val = idx_trainval[idx_val_local.ravel()]

        log.info("Iterative stratification: train=%d, val=%d, test=%d",
                 len(idx_train), len(idx_val), len(idx_test))
        return df.iloc[idx_train], df.iloc[idx_val], df.iloc[idx_test]

    except ImportError:
        log.warning("scikit-multilearn not installed — using random split")
        train_val, test = train_test_split(df, test_size=test_frac, random_state=seed)
        train, val = train_test_split(train_val, test_size=val_frac / (1 - test_frac), random_state=seed)
        return train, val, test


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dfs = []

    for name, parse_fn in [
        ("uniprot_toxins.tsv", parse_uniprot),
        ("arachnoserver_subset.tsv", parse_uniprot),
    ]:
        p = RAW_DIR / name
        if p.exists():
            dfs.append(parse_fn(p))

    venomkb_path = RAW_DIR / "venomkb_proteins.json"
    if venomkb_path.exists():
        dfs.append(parse_venomkb(venomkb_path))

    conoserver_path = RAW_DIR / "conoserver_sequences.fasta"
    if conoserver_path.exists():
        dfs.append(parse_conoserver(conoserver_path))

    if not dfs:
        log.error("No raw data found. Run scripts/download_data.py first.")
        return

    df = pd.concat(dfs, ignore_index=True)
    df = deduplicate(df)

    # Merge label vectors for same sequence from different sources
    df_dedup = (
        df.groupby("seq_hash")
        .agg({
            "accession": "first",
            "protein_name": "first",
            "organism_name": "first",
            "sequence": "first",
            "label_vector": lambda vs: np.clip(sum(vs), 0, 1).astype(np.float32),
            "source": lambda ss: "+".join(sorted(set(ss))),
        })
        .reset_index()
    )
    df_dedup["n_labels"] = df_dedup["label_vector"].apply(np.sum)
    df_dedup["label_uncertain"] = df_dedup["n_labels"] == 0

    log.info("Final dataset: %d unique proteins", len(df_dedup))

    # Label stats
    label_matrix = np.stack(df_dedup["label_vector"].values)
    stats = {
        "total": len(df_dedup),
        "label_counts": {
            name: int(label_matrix[:, i].sum())
            for i, name in enumerate(LABEL_NAMES)
        },
        "avg_labels_per_protein": float(label_matrix.sum(axis=1).mean()),
        "pct_multilabel": float((label_matrix.sum(axis=1) > 1).mean()),
    }
    with open(PROCESSED_DIR / "label_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    log.info("Label stats saved")

    # Split
    train_df, val_df, test_df = stratified_split(df_dedup, args.val_frac, args.test_frac, args.seed)

    df_dedup.to_parquet(PROCESSED_DIR / "dataset.parquet", index=False)
    train_df.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    val_df.to_parquet(PROCESSED_DIR / "val.parquet", index=False)
    test_df.to_parquet(PROCESSED_DIR / "test.parquet", index=False)

    log.info("Saved to %s/", PROCESSED_DIR)
    log.info("  train=%d, val=%d, test=%d", len(train_df), len(val_df), len(test_df))


if __name__ == "__main__":
    main()
