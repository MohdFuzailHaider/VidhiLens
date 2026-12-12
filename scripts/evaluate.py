import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import precision_recall_fscore_support


def evaluate_ranked_predictions(
    y_true,
    ranked_predictions,
    candidate_labels,
    k=5
):
    """
    Evaluate ranked multi-label statute retrieval.

    Parameters
    ----------
    y_true : list of sets/lists
        Gold statute labels for each query.

    ranked_predictions : list of lists
        Predicted statute labels, ordered from highest to lowest score.

    candidate_labels : list
        Complete candidate statute vocabulary.

    k : int
        Number of top-ranked statutes treated as predictions.

    Returns
    -------
    dict : evaluation metrics
    """

    if len(y_true) != len(ranked_predictions):
        raise ValueError("Gold labels and predictions must have equal length.")

    if k <= 0:
        raise ValueError("k must be a positive integer.")

    candidate_labels = list(candidate_labels)
    candidate_set = set(candidate_labels)

    # Normalize labels and validate them.
    y_true = [set(labels) for labels in y_true]
    ranked_predictions = [list(ranking) for ranking in ranked_predictions]

    for i, labels in enumerate(y_true):
        unknown = labels - candidate_set
        if unknown:
            raise ValueError(f"Unknown gold labels at query {i}: {unknown}")

    for i, ranking in enumerate(ranked_predictions):
        unknown = set(ranking) - candidate_set
        if unknown:
            raise ValueError(f"Unknown predicted labels at query {i}: {unknown}")

        if len(ranking) != len(set(ranking)):
            raise ValueError(f"Duplicate predictions at query {i}.")

    # Convert gold labels and top-K predictions into multi-hot matrices.
    mlb = MultiLabelBinarizer(classes=candidate_labels)

    y_true_bin = mlb.fit_transform(y_true)
    y_pred_topk = [
        set(ranking[:k]) for ranking in ranked_predictions
    ]
    y_pred_bin = mlb.transform(y_pred_topk)

    # Multi-label classification metrics.
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
        y_true_bin,
        y_pred_bin,
        average="micro",
        zero_division=0
    )

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_bin,
        y_pred_bin,
        average="macro",
        zero_division=0
    )

    # Ranking metrics.
    recall_at_k = []
    reciprocal_ranks = []
    ndcg_at_k = []

    for gold, ranking in zip(y_true, ranked_predictions):

        top_k = ranking[:k]
        relevant_found = len(gold.intersection(top_k))

        # Recall@K
        recall_at_k.append(
            relevant_found / len(gold) if gold else 0.0
        )

        # Reciprocal rank
        first_relevant_rank = None

        for rank, statute in enumerate(ranking, start=1):
            if statute in gold:
                first_relevant_rank = rank
                break

        reciprocal_ranks.append(
            1 / first_relevant_rank
            if first_relevant_rank is not None
            else 0.0
        )

        # nDCG@K (binary relevance)
        dcg = sum(
            1 / np.log2(rank + 1)
            for rank, statute in enumerate(top_k, start=1)
            if statute in gold
        )

        ideal_relevant_count = min(len(gold), k)

        idcg = sum(
            1 / np.log2(rank + 1)
            for rank in range(1, ideal_relevant_count + 1)
        )

        ndcg_at_k.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"precision@{k}_micro": micro_p,
        f"recall@{k}_micro": micro_r,
        f"f1@{k}_micro": micro_f1,

        f"precision@{k}_macro": macro_p,
        f"recall@{k}_macro": macro_r,
        f"f1@{k}_macro": macro_f1,

        f"recall@{k}": np.mean(recall_at_k),
        "mrr": np.mean(reciprocal_ranks),
        f"ndcg@{k}": np.mean(ndcg_at_k),
    }
