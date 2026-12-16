
"""
VidhiLens Evaluation Harness
----------------------------
Common evaluation module for:
    E0: Frequency baseline
    E1: BM25
    E2: SBERT
    Custom retrieval models

Expected inputs:
    gold_by_query:
        {query_id: [canonical_statute_label, ...]}

    ranked_by_query:
        {query_id: [statute_label_rank_1, ..., statute_label_rank_567]}

    candidate_labels:
        Complete list of unique canonical statute labels.

Metrics:
    Micro P/R/F1
    Macro per-statute P/R/F1 (supported labels)
    Macro per-statute P/R/F1 (all candidates)
    Macro per-query P/R/F1
    Recall@K
    MRR
    nDCG@K
"""

from collections import defaultdict
from math import log2, isfinite
from statistics import mean


DEFAULT_K_VALUES = tuple(range(1, 16))


# ---------------------------------------------------------
# 1. Basic validation
# ---------------------------------------------------------

def _validate_candidates(candidate_labels):
    candidates = list(candidate_labels)

    if not candidates:
        raise ValueError("Candidate catalogue cannot be empty.")

    if not all(isinstance(x, str) and x.strip() for x in candidates):
        raise ValueError("Every candidate must be a non-empty string.")

    if len(candidates) != len(set(candidates)):
        raise ValueError("Candidate catalogue contains duplicate labels.")

    return candidates


def _prepare_inputs(gold_by_query, ranked_by_query, candidate_labels):

    candidates = _validate_candidates(candidate_labels)
    candidate_set = set(candidates)

    if not gold_by_query:
        raise ValueError("Gold dataset cannot be empty.")

    if not isinstance(gold_by_query, dict):
        raise TypeError("gold_by_query must be a dictionary.")

    if not isinstance(ranked_by_query, dict):
        raise TypeError("ranked_by_query must be a dictionary.")

    extra_ids = set(ranked_by_query) - set(gold_by_query)

    if extra_ids:
        raise ValueError(
            f"Predictions contain unknown query IDs: "
            f"{list(extra_ids)[:5]}"
        )

    prepared_gold = {}
    prepared_rankings = {}

    for qid, labels in gold_by_query.items():

        if labels is None:
            labels = []

        if not isinstance(labels, (list, tuple, set)):
            raise TypeError(f"Gold labels for query {qid} must be a list.")

        gold = set(labels)

        unknown = gold - candidate_set

        if unknown:
            raise ValueError(
                f"Unknown gold labels for query {qid}: "
                f"{list(unknown)[:5]}"
            )

        prepared_gold[qid] = gold

        ranking = ranked_by_query.get(qid)

        if ranking is None:
            raise ValueError(f"Missing ranking for query {qid}.")

        if not isinstance(ranking, (list, tuple)):
            raise TypeError(f"Ranking for query {qid} must be a list.")

        if len(ranking) != len(candidates):
            raise ValueError(
                f"Query {qid}: expected a full ranking of "
                f"{len(candidates)} candidates, got {len(ranking)}."
            )

        if len(ranking) != len(set(ranking)):
            raise ValueError(
                f"Query {qid}: ranking contains duplicate candidates."
            )

        if set(ranking) != candidate_set:
            raise ValueError(
                f"Query {qid}: ranking must contain every candidate "
                "exactly once."
            )

        prepared_rankings[qid] = list(ranking)

    return prepared_gold, prepared_rankings, candidates


# ---------------------------------------------------------
# 2. Deterministic ranking helper
# ---------------------------------------------------------

def rank_candidates(scores):
    """
    Rank all candidate labels by score descending.
    Exact score ties are broken alphabetically.

    scores:
        {canonical_statute_label: numeric_score}
    """

    if not scores:
        raise ValueError("Scores cannot be empty.")

    checked = []

    for label, score in scores.items():

        if not isinstance(label, str) or not label.strip():
            raise ValueError("Candidate labels must be non-empty strings.")

        score = float(score)

        if not isfinite(score):
            raise ValueError(f"Non-finite score for {label}.")

        checked.append((label, score))

    checked.sort(key=lambda item: (-item[1], item[0]))

    return [label for label, score in checked]


# ---------------------------------------------------------
# 3. Set-based metric calculations
# ---------------------------------------------------------

def _prf(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def _micro_metrics(gold_by_query, predictions_by_query):

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for qid, gold in gold_by_query.items():

        predicted = predictions_by_query[qid]

        total_tp += len(gold & predicted)
        total_fp += len(predicted - gold)
        total_fn += len(gold - predicted)

    result = _prf(total_tp, total_fp, total_fn)

    result.update({
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn
    })

    return result


def _macro_per_query(gold_by_query, predictions_by_query):

    scores = []

    for qid, gold in gold_by_query.items():

        predicted = predictions_by_query[qid]

        tp = len(gold & predicted)
        fp = len(predicted - gold)
        fn = len(gold - predicted)

        scores.append(_prf(tp, fp, fn))

    return {
        metric: mean([item[metric] for item in scores])
        for metric in ("precision", "recall", "f1")
    }


def _macro_per_statute(
    gold_by_query,
    predictions_by_query,
    candidate_labels,
    scope="supported"
):

    if scope not in ("supported", "all"):
        raise ValueError("scope must be 'supported' or 'all'.")

    gold_support = set()
    prediction_support = set()

    for qid in gold_by_query:

        gold_support.update(gold_by_query[qid])
        prediction_support.update(predictions_by_query[qid])

    if scope == "all":
        labels = list(candidate_labels)
    else:
        labels = sorted(gold_support | prediction_support)

    if not labels:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "num_labels": 0
        }

    per_label_scores = []

    for label in labels:

        tp = fp = fn = 0

        for qid, gold in gold_by_query.items():

            predicted = predictions_by_query[qid]

            in_gold = label in gold
            in_predicted = label in predicted

            if in_gold and in_predicted:
                tp += 1
            elif in_predicted:
                fp += 1
            elif in_gold:
                fn += 1

        per_label_scores.append(_prf(tp, fp, fn))

    result = {
        metric: mean([item[metric] for item in per_label_scores])
        for metric in ("precision", "recall", "f1")
    }

    result["num_labels"] = len(labels)

    return result


# ---------------------------------------------------------
# 4. Ranking metric calculations
# ---------------------------------------------------------

def _recall_at_k(gold, ranking, k):

    if not gold:
        return None

    retrieved = set(ranking[:k])

    return len(gold & retrieved) / len(gold)


def _reciprocal_rank(gold, ranking):

    if not gold:
        return None

    for rank, label in enumerate(ranking, start=1):

        if label in gold:
            return 1.0 / rank

    return 0.0


def _ndcg_at_k(gold, ranking, k):

    if not gold:
        return None

    dcg = 0.0

    for rank, label in enumerate(ranking[:k], start=1):

        relevance = 1 if label in gold else 0

        dcg += relevance / log2(rank + 1)

    ideal_relevant = min(len(gold), k)

    idcg = sum(
        1.0 / log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    return dcg / idcg if idcg else 0.0


# ---------------------------------------------------------
# 5. Main evaluation function
# ---------------------------------------------------------

def evaluate(
    gold_by_query,
    ranked_by_query,
    candidate_labels,
    k_values=DEFAULT_K_VALUES
):
    """
    Evaluate complete rankings for all queries.

    Returns a nested dictionary containing metrics for each K.
    """

    gold, rankings, candidates = _prepare_inputs(
        gold_by_query,
        ranked_by_query,
        candidate_labels
    )

    k_values = tuple(sorted(set(k_values)))

    if not k_values:
        raise ValueError("At least one K value is required.")

    if any(
        isinstance(k, bool)
        or not isinstance(k, int)
        or k < 1
        or k > len(candidates)
        for k in k_values
    ):
        raise ValueError("Every K must be an integer between 1 and catalogue size.")

    nonempty_gold_queries = sum(
        bool(labels) for labels in gold.values()
    )

    results = {
        "num_queries": len(gold),
        "num_candidates": len(candidates),
        "num_nonempty_gold_queries": nonempty_gold_queries,
        "num_empty_gold_queries": (
            len(gold) - nonempty_gold_queries
        ),
        "k_results": {},
        "ranking_metrics": {
            "mrr": 0.0,
            "evaluated_queries": nonempty_gold_queries
        }
    }

    # MRR uses the complete ranking.
    reciprocal_ranks = []

    for qid, gold_labels in gold.items():

        if gold_labels:
            reciprocal_ranks.append(
                _reciprocal_rank(gold_labels, rankings[qid])
            )

    results["ranking_metrics"]["mrr"] = (
        mean(reciprocal_ranks) if reciprocal_ranks else 0.0
    )

    # Evaluate each requested cutoff.
    for k in k_values:

        predictions = {
            qid: set(ranking[:k])
            for qid, ranking in rankings.items()
        }

        micro = _micro_metrics(gold, predictions)

        macro_supported = _macro_per_statute(
            gold, predictions, candidates, scope="supported"
        )

        macro_all = _macro_per_statute(
            gold, predictions, candidates, scope="all"
        )

        macro_query = _macro_per_query(gold, predictions)

        recalls = []
        ndcgs = []

        for qid, gold_labels in gold.items():

            recall = _recall_at_k(
                gold_labels, rankings[qid], k
            )

            ndcg = _ndcg_at_k(
                gold_labels, rankings[qid], k
            )

            if recall is not None:
                recalls.append(recall)

            if ndcg is not None:
                ndcgs.append(ndcg)

        results["k_results"][k] = {
            "micro": micro,
            "macro_supported_statutes": macro_supported,
            "macro_all_candidates": macro_all,
            "macro_per_query": macro_query,
            "recall_at_k": (
                mean(recalls) if recalls else 0.0
            ),
            "ndcg_at_k": (
                mean(ndcgs) if ndcgs else 0.0
            ),
            "ranking_evaluated_queries": len(recalls)
        }

    return results


# ---------------------------------------------------------
# 6. Validation-based K selection
# ---------------------------------------------------------

def select_best_k(results):

    k_results = results.get("k_results", {})

    if not k_results:
        raise ValueError("No K evaluation results available.")

    # Highest micro F1; smaller K wins exact ties.
    best_k = min(
        k_results,
        key=lambda k: (
            -k_results[k]["micro"]["f1"],
            k
        )
    )

    return {
        "best_k": best_k,
        "best_validation_micro_f1": (
            k_results[best_k]["micro"]["f1"]
        )
    }
