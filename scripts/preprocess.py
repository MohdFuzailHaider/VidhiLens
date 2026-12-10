"""Prepare the ILSIC-Lay benchmark from locally supplied, decompressed files.

No downloads, model training, network calls or query-level logging.
Use only in an environment authorized to process the source dataset.

Usage:
    python scripts/preprocess.py --input-dir /path/to/raw --output-dir /path/to/processed
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

RAW_FILES = (
    "FT-Layman-train.jsonl", "FT-Layman-dev.jsonl", "FT-Layman-test.jsonl",
    "section-formal-texts.json", "section-texts.json", "id-act-meta.json",
    "id-section-meta.json",
)
OUTPUT_FILES = ("train.jsonl", "dev.jsonl", "test.jsonl", "statutes.jsonl")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_queries(path):
    df = pd.read_json(path, lines=True)
    require(set(df.columns) == {"instruction", "answer"} and len(df) > 0,
            f"Unexpected schema or empty split: {path.name}")
    valid_queries = df["instruction"].map(lambda q: isinstance(q, str) and bool(q.strip()))
    valid_answers = df["answer"].map(lambda a: isinstance(a, list) and bool(a) and all(
        isinstance(s, str) and bool(s.strip()) for s in a))
    require(valid_queries.all() and valid_answers.all(),
            f"Invalid query/label records in {path.name}; no records dropped")
    return df


def clean_training(df):
    def merge_labels(answer_lists):
        return list(dict.fromkeys(label for answers in answer_lists for label in answers))
    return df.groupby("instruction", sort=False)["answer"].agg(merge_labels).reset_index()


def labels_of(df):
    return {label for answers in df["answer"] for label in answers}


def positive_pairs(df):
    return {(q, s) for q, labels in zip(df["instruction"], df["answer"]) for s in labels}


def normalize_query(q):
    # Detection only; never used to modify the saved model inputs.
    return " ".join(q.casefold().split())


def check_corpus(formal, short, metadata):
    for name, corpus in (("formal", formal), ("short-key", short)):
        require(isinstance(corpus, dict) and bool(corpus), f"Invalid {name} corpus")
        require(all(isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip()
                    for k, v in corpus.items()), f"Invalid label or text in {name} corpus")
    require(isinstance(metadata, dict) and set(short) == set(metadata),
            "Short-key corpus and metadata keys differ")
    require(set(formal.values()) == set(short.values()), "Corpus text sets differ")


def prepare(input_dir, output_dir):
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    require(input_dir != output_dir, "Use a separate output directory")
    for name in RAW_FILES:
        require((input_dir / name).is_file(), f"Missing source file: {name}")
    # Refuse to write through symlinks to source or other files.
    for name in (*OUTPUT_FILES, "manifest.json"):
        require(not (output_dir / name).is_symlink(), f"Output is a symlink: {name}")

    train, dev, test = [read_queries(input_dir / name) for name in RAW_FILES[:3]]
    formal, short, act_meta, section_meta = [load_json(input_dir / name) for name in RAW_FILES[3:]]
    check_corpus(formal, short, section_meta)
