import unittest

import torch

from multi_roi.fusion import fuse_logits, predict_class
from multi_roi.inference import forward_views


class CountingClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor([0.1, 0.2, 0.3]))
        self.seen = 0

    def forward(self, inputs):
        self.seen += inputs.shape[0]
        return inputs.mean(dim=(2, 3)) + self.bias


class FusionTests(unittest.TestCase):
    def test_logit_and_probability_average_are_different(self):
        logits = torch.tensor([[10.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
        self.assertEqual(int(predict_class(logits, "logit_average")), 0)
        self.assertEqual(int(predict_class(logits, "probability_average")), 1)
        self.assertEqual(int(predict_class(logits, "majority_vote")), 1)

    def test_sample_and_view_dimensions_are_separate(self):
        logits = torch.tensor([[[2.0, 0.0], [2.0, 0.0]], [[0.0, 2.0], [0.0, 2.0]]])
        scores = fuse_logits(logits)
        self.assertEqual(tuple(scores.shape), (2, 2))
        self.assertEqual(predict_class(logits).tolist(), [0, 1])
        torch.testing.assert_close(scores.sum(dim=1), torch.ones(2))

    def test_majority_ties_use_mean_probability(self):
        logits = torch.tensor([[0.0, 1.0], [10.0, 0.0]])
        self.assertEqual(int(predict_class(logits, "majority_vote")), 0)
        self.assertEqual(int(predict_class(torch.zeros(2, 2), "majority_vote")), 0)

    def test_chunking_forwards_each_view_once(self):
        inputs = torch.rand(27, 3, 8, 8)
        full, chunked = CountingClassifier(), CountingClassifier()
        expected = forward_views(full, inputs, 27)
        actual = forward_views(chunked, inputs, 5)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(chunked.seen, 27)
        self.assertEqual(tuple(actual.shape), (27, 3))

    def test_invalid_logits_raise(self):
        for logits in (torch.empty(0, 2), torch.ones(2), torch.tensor([[float("nan"), 1.0]])):
            with self.assertRaises(ValueError):
                fuse_logits(logits)
