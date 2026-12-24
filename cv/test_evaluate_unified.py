"""Synthetic regression tests for the fixed-distance VisionEvac evaluator."""
import unittest

import pandas as pd

from evaluate_unified import MATCH_DISTANCE_M, evaluate_trajectories, detection_scores


def data(rows, identity):
    return pd.DataFrame(rows, columns=["frame", identity, "x", "y"])


class UnifiedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.gt = data([(0, 1, -1, 0), (1, 1, -1, 0), (2, 1, -1, 0)], "id")
        self.kwargs = dict(start_frame=0, end_frame=2, approach_box=(-2, 0, -1, 1),
                           width_m=1.2, fps=25, split="train", clip_id="synthetic", method="test")

    def score(self, pred):
        return evaluate_trajectories(self.gt, pred, **self.kwargs)

    def test_perfect(self):
        scores = self.score(self.gt.rename(columns={"id": "track_id"}))
        for metric in ["recall", "precision", "f1", "mota", "idf1"]:
            self.assertEqual(scores[metric], 1.0)
        self.assertEqual(scores["motp_m"], 0)
        self.assertEqual(scores["id_switches"], 0)
        self.assertEqual(scores["queue_mae_people"], 0)
        self.assertEqual(scores["frames_evaluated"], 3)

    def test_empty_predictions(self):
        scores = self.score(data([], "track_id"))
        self.assertEqual(scores["recall"], 0)
        self.assertEqual(scores["mota"], 0)
        self.assertEqual(scores["idf1"], 0)
        self.assertIsNone(scores["precision"])
        self.assertIsNone(scores["motp_m"])
        self.assertEqual(scores["mot_misses"], 3)
        self.assertEqual(scores["frames_without_predictions"], 3)

    def test_threshold_boundary(self):
        pred = self.gt.rename(columns={"id": "track_id"})
        for shift, recall in [(0.499, 1), (0.5, 1), (0.501, 0)]:
            shifted = pred.assign(y=shift)
            scores = self.score(shifted)
            self.assertEqual(scores["recall"], recall)
            self.assertEqual(scores["mot_matches"], 3 * recall)
        with self.assertRaises(ValueError):
            detection_scores(self.gt, pred, [0, 1, 2], self.kwargs["approach_box"], max_dist=1.0)

    def test_missing_and_shifted_id(self):
        pred = data([(0, 1, -1, 0), (2, 2, -1, 0)], "track_id")
        scores = self.score(pred)
        self.assertAlmostEqual(scores["recall"], 2 / 3)
        self.assertEqual(scores["mot_misses"], 1)
        self.assertEqual(scores["id_switches"], 1)
        self.assertEqual(scores["frames_without_predictions"], 1)

    def test_extra_and_empty_source_frames(self):
        self.gt = self.gt.iloc[:1]
        scores = self.score(data([(0, 1, -1, 0), (1, 2, -1, 0)], "track_id"))
        self.assertEqual(scores["frames_evaluated"], 3)
        self.assertEqual(scores["precision"], 0.5)
        self.assertEqual(scores["mot_false_positives"], 1)

    def test_flow_requires_adjacent_frames_and_width(self):
        self.gt = data([(0, 1, 0.9, 0), (1, 1, 1.1, 0),
                        (0, 2, 0.9, 0), (2, 2, 1.1, 0),
                        (0, 3, 0.9, 1), (1, 3, 1.1, 1)], "id")
        scores = self.score(self.gt.rename(columns={"id": "track_id"}))
        self.assertEqual(scores["gt_exits"], 1)
        self.assertEqual(scores["pred_exits"], 1)
        self.assertEqual(scores["flow_mae_p_s"], 0)

    def test_duplicate_ids_rejected(self):
        pred = data([(0, 1, -1, 0), (0, 1, -1, 0)], "track_id")
        with self.assertRaises(ValueError):
            self.score(pred)


if __name__ == "__main__":
    unittest.main()
