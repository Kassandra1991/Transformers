"""Tests for the causal self-attention model."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from attention_model import (
        build_attention_model,
        causal_mask,
        comparison_loss,
        eval_positions,
        generate,
        make_batch,
        train_attention,
        windows_before,
    )
    from next_token_model import NextTokenModel


@unittest.skipIf(torch is None, "PyTorch is not installed. Use .venv/bin/python.")
class AttentionModelTests(unittest.TestCase):
    def setUp(self):
        self.model = build_attention_model(20, context_size=8, embedding_size=16)
        generator = torch.Generator().manual_seed(0)
        self.inputs = torch.randint(20, (3, 8), generator=generator)

    def weights(self, inputs):
        with torch.no_grad():
            return self.model(inputs, return_weights=True)[1]

    def test_causal_mask_hides_future(self):
        expected = [[True, False, False], [True, True, False], [True, True, True]]
        self.assertEqual(causal_mask(3).tolist(), expected)

    def test_future_weights_are_zero(self):
        weights = self.weights(self.inputs)
        self.assertTrue((weights[:, ~causal_mask(8)] == 0).all())

    def test_weights_sum_to_one(self):
        # Check both a full window and a shorter one.
        for length in (8, 5):
            sums = self.weights(self.inputs[:, :length]).sum(dim=-1)
            self.assertTrue(torch.allclose(sums, torch.ones_like(sums)))

    def test_changing_future_tokens_does_not_change_the_past(self):
        changed = self.inputs.clone()
        changed[:, 5:] = (changed[:, 5:] + 1) % 20
        with torch.no_grad():
            before = self.model(self.inputs)
            after = self.model(changed)
        self.assertTrue(torch.allclose(before[:, :5], after[:, :5], atol=1e-6))
        self.assertFalse(torch.allclose(before[:, 5:], after[:, 5:]))

    def test_targets_are_shifted_by_one(self):
        ids = torch.arange(100)
        inputs, targets = make_batch(ids, 8, 4, torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(targets, inputs + 1))

    def test_comparison_uses_same_targets_for_both_models(self):
        ids = torch.arange(100)
        positions = eval_positions(100, count=10, longest_context=8)
        short_inputs, short_targets = windows_before(ids, positions, 4)
        long_inputs, long_targets = windows_before(ids, positions, 8)
        self.assertTrue(torch.equal(short_targets, long_targets))
        self.assertTrue(torch.equal(short_inputs, long_inputs[:, -4:]))
        self.assertTrue(torch.equal(long_inputs[:, -1] + 1, long_targets))

        small = ids % 20
        for model in (self.model, NextTokenModel(20)):
            self.assertGreater(comparison_loss(model, small, positions), 0)

    def test_training_lowers_loss(self):
        ids = torch.arange(10).repeat(50)
        history = train_attention(self.model, ids, ids, steps=100, report_every=100,
                                  learning_rate=0.02)
        _, train_start, val_start = history[0]
        _, train_end, val_end = history[-1]
        self.assertLess(train_end, train_start / 2)
        self.assertLess(val_end, val_start / 2)

    def test_generate_beyond_context_size(self):
        sample = generate(self.model, [1, 2], length=12)
        self.assertEqual(len(sample), 14)
        self.assertEqual(sample[:2], [1, 2])


if __name__ == "__main__":
    unittest.main()
