"""
Helllooo reader!

This is Synthetic regression tests for VidhiLens' public evaluation harness.

To Run from the repository root use the code:
    python -m unittest discover -s tests -v

These tests use synthetic labels and rankings only. They do not load ILSIC data.
"""

import math
import unittest

from scripts.evaluate import evaluate, rank_candidates, select_best_k


class TestRankCandidates(unittest.TestCase):
    def test_descending_score_and_alphabetical_tie_break(self):
        scores = {
            "Section C": 0.4,
            "Section B": 0.9,
            "Section A": 0.9,
            "Section D": -0.1,
        }
        self.assertEqual(
            rank_candidates(scores),
            ["Section A", "Section B", "Section C", "Section D"],
        )

    def test_rejects_empty_or_non_finite_scores(self):
        with self.assertRaises(ValueError):
            rank_candidates({})
        with self.assertRaises(ValueError):
            rank_candidates({"A": float("nan")})
        with self.assertRaises(ValueError):
            rank_candidates({"A": float("inf")})


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.candidates = ["A", "B", "C", "D"]

    def test_multilabel_metrics_and_ranking_metrics(self):
        gold = {
            "q1": ["A", "B"],
            "q2": ["C"],
            "q3": [],
        }
        rankings = {
            "q1": ["A", "B", "C", "D"],
            "q2": ["B", "C", "A", "D"],
            "q3": ["C", "B", "A", "D"],
        }

        result = evaluate(gold, rankings, self.candidates, k_values=(1, 2))

        self.assertEqual(result["num_queries"], 3)
        self.assertEqual(result["num_candidates"], 4)
        self.assertEqual(result["num_nonempty_gold_queries"], 2)
        self.assertEqual(result["num_empty_gold_queries"], 1)

        at_1 = result["k_results"][1]
        self.assertAlmostEqual(at_1["micro"]["precision"], 1 / 3)
        self.assertAlmostEqual(at_1["micro"]["recall"], 1 / 3)
        self.assertAlmostEqual(at_1["micro"]["f1"], 1 / 3)
        self.assertAlmostEqual(at_1["recall_at_k"], 0.25)
        self.assertAlmostEqual(at_1["ndcg_at_k"], 0.5)

        at_2 = result["k_results"][2]
        self.assertAlmostEqual(at_2["micro"]["precision"], 0.5)
        self.assertAlmostEqual(at_2["micro"]["recall"], 1.0)
        self.assertAlmostEqual(at_2["micro"]["f1"], 2 / 3)
        self.assertAlmostEqual(at_2["recall_at_k"], 1.0)
        self.assertAlmostEqual(
            at_2["ndcg_at_k"], (1.0 + 1 / math.log2(3)) / 2
        )
        self.assertAlmostEqual(result["ranking_metrics"]["mrr"], 0.75)
        self.assertEqual(result["ranking_metrics"]["evaluated_queries"], 2)

    def test_supported_macro_and_all_candidate_macro_have_distinct_scopes(self):
        gold = {"q1": ["A"]}
        rankings = {"q1": ["A", "B", "C", "D"]}
        result = evaluate(gold, rankings, self.candidates, k_values=(1,))
        metrics = result["k_results"][1]

        self.assertEqual(
            metrics["macro_supported_statutes"]["num_labels"], 1
        )
        self.assertEqual(metrics["macro_all_candidates"]["num_labels"], 4)
        self.assertAlmostEqual(
            metrics["macro_supported_statutes"]["f1"], 1.0
        )
        self.assertAlmostEqual(metrics["macro_all_candidates"]["f1"], 0.25)

    def test_empty_gold_queries_are_counted_but_excluded_from_ranking_averages(self):
        gold = {"empty": [], "known": ["A"]}
        rankings = {
            "empty": ["B", "A", "C", "D"],
            "known": ["A", "B", "C", "D"],
        }
        result = evaluate(gold, rankings, self.candidates, k_values=(1,))

        self.assertEqual(result["num_empty_gold_queries"], 1)
        self.assertEqual(result["ranking_metrics"]["evaluated_queries"], 1)
        # The empty-gold query's top-1 prediction is a false positive for micro P/R/F1.
        self.assertAlmostEqual(result["k_results"][1]["micro"]["precision"], 0.5)
        self.assertAlmostEqual(result["k_results"][1]["micro"]["recall"], 1.0)
        self.assertAlmostEqual(result["k_results"][1]["micro"]["f1"], 2 / 3)

    def test_rejects_incomplete_duplicate_unknown_and_missing_rankings(self):
        gold = {"q1": ["A"]}
        bad_rankings = [
            {"q1": ["A", "B", "C"]},                 # incomplete
            {"q1": ["A", "A", "C", "D"]},          # duplicate
            {"q1": ["A", "B", "C", "X"]},          # unknown candidate
            {},                                         # missing query ranking
            {"q1": ["A", "B", "C", "D"], "q2": ["A", "B", "C", "D"]},
        ]
        for rankings in bad_rankings:
            with self.subTest(rankings=rankings):
                with self.assertRaises((TypeError, ValueError)):
                    evaluate(gold, rankings, self.candidates, k_values=(1,))

    def test_rejects_unknown_gold_labels_and_invalid_cutoffs(self):
        with self.assertRaises(ValueError):
            evaluate(
                {"q1": ["not-in-corpus"]},
                {"q1": self.candidates},
                self.candidates,
                k_values=(1,),
            )

        valid_gold = {"q1": ["A"]}
        valid_rankings = {"q1": self.candidates}
        for bad_k in ((0,), (5,), (1.5,), (True,), ()):
            with self.subTest(k_values=bad_k):
                with self.assertRaises(ValueError):
                    evaluate(valid_gold, valid_rankings, self.candidates, k_values=bad_k)

    def test_deduplicates_repeated_gold_labels_as_a_set(self):
        gold = {"q1": ["A", "A", "B"]}
        rankings = {"q1": ["A", "B", "C", "D"]}
        result = evaluate(gold, rankings, self.candidates, k_values=(2,))
        self.assertAlmostEqual(result["k_results"][2]["micro"]["precision"], 1.0)
        self.assertAlmostEqual(result["k_results"][2]["micro"]["recall"], 1.0)
        self.assertAlmostEqual(result["k_results"][2]["micro"]["f1"], 1.0)


class TestSelectBestK(unittest.TestCase):
    def test_smaller_k_wins_an_exact_micro_f1_tie(self):
        results = {
            "k_results": {
                1: {"micro": {"f1": 0.5}},
                2: {"micro": {"f1": 0.5}},
                3: {"micro": {"f1": 0.4}},
            }
        }
        self.assertEqual(
            select_best_k(results),
            {"best_k": 1, "best_validation_micro_f1": 0.5},
        )

    def test_rejects_empty_results(self):
        with self.assertRaises(ValueError):
            select_best_k({"k_results": {}})


if __name__ == "__main__":
    unittest.main()
