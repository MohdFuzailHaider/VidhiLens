# VidhiLens

VidhiLens investigates AI-based retrieval of Indian statutory provisions from ordinary-language citizen queries.

The project explores the semantic gap between everyday legal descriptions and formal statutory language through information retrieval and domain-adapted machine learning.

## Repository Structure

```text
VidhiLens/
├── scripts/
│   ├── preprocess.py
│   └── evaluate.py
├── tests/
│   └── test_evaluate.py
├── .gitignore
└── README.md
```

## Current Components

### 1. Data Preprocessing

`scripts/preprocess.py`

Provides a reproducible preprocessing pipeline for preparing training data and the canonical statutory corpus, with integrity checks and manifest generation.

### 2. Evaluation Harness

`scripts/evaluate.py`

Provides a common evaluation framework supporting:

- Micro and macro Precision, Recall and F1
- Recall@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG)
- Deterministic candidate ranking
- Validation-based K selection

### 3. Automated Tests

`tests/test_evaluate.py`

Contains synthetic regression tests for evaluator behaviour, metric calculations, ranking validation and deterministic selection.

Run the tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

## Research Scope

The initial research benchmark uses ILSIC-Lay and a canonical corpus of 567 statutory provisions.

Planned retrieval experiments:

- E0: Training-label frequency baseline
- E1: BM25
- E2: Pretrained SBERT
- E5: Fine-tuned bi-encoder
- E6: Filtered hard-negative training

## Research Status

The project is under active development. No retrieval performance improvements are claimed until experiments have been executed and evaluated.

This repository contains engineering code and documentation, not the restricted research datasets or private experiment records.
