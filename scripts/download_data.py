"""
scripts/download_data.py

Fetch venom protein sequences and annotations from:
  1. UniProt REST API  — keyword KW-0800 (Toxin) with taxonomic filters
  2. VenomKB           — public JSON dump
  3. ConoServer        — conotoxin sequences (optional)

Outputs:
  data/raw/uniprot_toxins.tsv
  data/raw/venomkb_proteins.json
  data/raw/conoserver_sequences.fasta  (if reachable)
"""

import os
import re
import sys
import json
import time
import logging
import argparse
import requests
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ── UniProt ──────────────────────────────────────────────────────────────────

UNIPROT_REST = "https://rest.uniprot.org/uniprotkb/search"

UNIPROT_QUERY = (
    "keyword:KW-0800"                              # Toxin
    " AND (taxonomy_id:8570"                       # Serpentes
    " OR taxonomy_id:6845"                         # Scorpiones
    " OR taxonomy_id:6893"                         # Araneae
    " OR taxonomy_id:6306"                         # Cnidaria (sea anemone etc.)
    " OR taxonomy_id:6447"                         # Mollusca (cone snails)
    " OR taxonomy_id:8292"                         # Amphibia (frogs)
    " OR taxonomy_id:7399)"                        # Hymenoptera (bees/wasps)
    " AND reviewed:true"                           # Swiss-Prot only (high quality)
    " AND length:[20 TO 2000]"                     # exclude tiny/huge outliers
)

# FIX: correct UniProt REST API v2 field names
#   - taxonomy_id  →  organism_id
#   - go           →  go_p,go_f,go_c  (biological process / molecular function / cellular component)
#   - removed ft_signal, ft_propep, ft_chain (not used in preprocessing, avoided 400)
#   - cc_function  →  kept (valid field name)
UNIPROT_FIELDS = ",".join([
    "accession",
    "id",
    "protein_name",
    "organism_name",
    "organism_id",       # was taxonomy_id — invalid field name
    "length",
    "sequence",
    "keyword",
    "go_p",              # was go — invalid; split into go_p / go_f / go_c
    "go_f",
    "go_c",
    "cc_function",
])


def fetch_uniprot(
    query: str = UNIPROT_QUERY,
    fields: str = UNIPROT_FIELDS,
    fmt: str = "tsv",
    page_size: int = 500,
) -> pd.DataFrame:
    """Stream all pages from UniProt REST API."""
    all_rows: List[Dict] = []
    params = {
        "query": query,
        "fields": fields,
        "format": fmt,
        "size": page_size,
    }
    headers = {"Accept": "text/plain"}

    log.info("Fetching UniProt (query=%s)...", query[:80])
    page = 0
    col_names = None
    cursor = None

    while True:
        if cursor:
            params["cursor"] = cursor
        else:
            params.pop("cursor", None)

        resp = requests.get(UNIPROT_REST, params=params, headers=headers, timeout=60)
        if not resp.ok:
            log.error("UniProt HTTP %d: %s", resp.status_code, resp.text[:300])
            resp.raise_for_status()

        lines = resp.text.strip().split("\n")
        if not lines or (len(lines) == 1 and not lines[0]):
            break

        if page == 0:
            col_names = lines[0].split("\t")
            data_lines = lines[1:]
        else:
            data_lines = lines  # no header on continuation pages

        for line in data_lines:
            if line:
                vals = line.split("\t")
                if len(vals) == len(col_names):
                    all_rows.append(dict(zip(col_names, vals)))

        # Check for next-page cursor in Link header
        link = resp.headers.get("Link", "")
        if 'rel="next"' in link:
            m = re.search(r'cursor=([^&>]+)', link)
            cursor = m.group(1) if m else None
        else:
            cursor = None

        log.info("  Page %d — %d records so far", page, len(all_rows))
        page += 1
        time.sleep(0.3)  # polite rate limiting

        if cursor is None:
            break

    df = pd.DataFrame(all_rows)
    log.info("UniProt: fetched %d proteins total", len(df))
    return df


def download_uniprot(output_path: Path = RAW_DIR / "uniprot_toxins.tsv") -> Path:
    if output_path.exists():
        log.info("UniProt cache hit: %s", output_path)
        return output_path

    df = fetch_uniprot()
    df.to_csv(output_path, sep="\t", index=False)
    log.info("Saved %d rows → %s", len(df), output_path)
    return output_path


# ── VenomKB ──────────────────────────────────────────────────────────────────

VENOMKB_URL = "https://venomkb.org/api/proteins?format=json"

def download_venomkb(output_path: Path = RAW_DIR / "venomkb_proteins.json") -> Path:
    if output_path.exists():
        log.info("VenomKB cache hit: %s", output_path)
        return output_path

    log.info("Fetching VenomKB...")
    try:
        resp = requests.get(VENOMKB_URL, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        log.info("VenomKB: saved %d proteins → %s", len(data), output_path)
    except Exception as e:
        log.warning("VenomKB download failed: %s — using empty fallback", e)
        with open(output_path, "w") as f:
            json.dump([], f)

    return output_path


# ── ConoServer ───────────────────────────────────────────────────────────────

CONOSERVER_URL = "http://www.conoserver.org/data/conoserver.fasta"

def download_conoserver(output_path: Path = RAW_DIR / "conoserver_sequences.fasta") -> Path:
    if output_path.exists():
        log.info("ConoServer cache hit: %s", output_path)
        return output_path

    log.info("Fetching ConoServer...")
    try:
        resp = requests.get(CONOSERVER_URL, timeout=60)
        resp.raise_for_status()
        output_path.write_text(resp.text)
        n = resp.text.count(">")
        log.info("ConoServer: saved %d sequences → %s", n, output_path)
    except Exception as e:
        log.warning("ConoServer unavailable: %s", e)
        output_path.write_text("")  # empty placeholder

    return output_path


# ── ArachnoServer subset (via UniProt spider query) ──────────────────────────

def download_arachnoserver_subset(
    output_path: Path = RAW_DIR / "arachnoserver_subset.tsv",
) -> Path:
    if output_path.exists():
        log.info("ArachnoServer subset cache hit: %s", output_path)
        return output_path

    spider_query = (
        "keyword:KW-0800 AND taxonomy_id:6893"
        " AND reviewed:true AND length:[10 TO 500]"
    )
    df = fetch_uniprot(query=spider_query)
    df.to_csv(output_path, sep="\t", index=False)
    log.info("Spider toxins: saved %d → %s", len(df), output_path)
    return output_path


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download venom protein data")
    parser.add_argument("--no-uniprot", action="store_true")
    parser.add_argument("--no-venomkb", action="store_true")
    parser.add_argument("--no-conoserver", action="store_true")
    parser.add_argument("--no-arachno", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    args = parser.parse_args()

    if args.force:
        for pattern in ("*.tsv", "*.json", "*.fasta"):
            for f in RAW_DIR.glob(pattern):
                f.unlink()

    paths = {}
    if not args.no_uniprot:
        paths["uniprot"] = download_uniprot()
    if not args.no_venomkb:
        paths["venomkb"] = download_venomkb()
    if not args.no_conoserver:
        paths["conoserver"] = download_conoserver()
    if not args.no_arachno:
        paths["arachnoserver"] = download_arachnoserver_subset()

    log.info("\n=== Downloads Complete ===")
    for name, path in paths.items():
        size = path.stat().st_size / 1024
        log.info("  %-20s  %s  (%.1f KB)", name, path.name, size)


if __name__ == "__main__":
    main()
