"""Tests for the tiny next-token prediction model."""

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
    from next_token_model import (
        CONTEXT_SIZE,
        EMBEDDING_SIZE,
        build_model,
        build_tokenizer_and_ids,
        generate,
        make_examples,
        measure_loss,
        train,
    )


# The earlier tokenizer tests need no PyTorch, so skip only these tests.
@unittest.skipIf(torch is None, "PyTorch is not installed. Use .venv/bin/python.")
class NextTokenModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tokenizer, cls.ids = build_tokenizer_and_ids()
        cls.vocab_size = len(tokenizer.token_to_id)
        cls.inputs, cls.targets = make_examples(cls.ids)

    def setUp(self):
        self.model = build_model(self.vocab_size)

    def test_shapes(self):
        count = len(self.ids) - CONTEXT_SIZE
        self.assertEqual(tuple(self.inputs.shape), (count, CONTEXT_SIZE))
        self.assertEqual(tuple(self.targets.shape), (count,))
        self.assertEqual(
            tuple(self.model.embedding.weight.shape), (self.vocab_size, EMBEDDING_SIZE)
        )
        self.assertEqual(tuple(self.model(self.inputs).shape), (count, self.vocab_size))

    def test_targets_are_shifted_by_one(self):
        inputs, targets = make_examples([10, 11, 12, 13, 14], context_size=3)
        self.assertEqual(inputs.tolist(), [[10, 11, 12], [11, 12, 13]])
        self.assertEqual(targets.tolist(), [13, 14])

        # With a window of one token this is the classic shift.
        inputs, targets = make_examples([10, 11, 12], context_size=1)
        self.assertEqual(inputs.flatten().tolist(), [10, 11])
        self.assertEqual(targets.tolist(), [11, 12])

    def test_training_lowers_loss_and_changes_embedding(self):
        token_id = self.ids[0]
        loss_before = measure_loss(self.model, self.inputs, self.targets)
        vector_before = self.model.embedding.weight[token_id].detach().clone()

        train(self.model, self.inputs, self.targets, steps=100)

        loss_after = measure_loss(self.model, self.inputs, self.targets)
        self.assertLess(loss_after, loss_before / 2)
        self.assertFalse(torch.equal(vector_before, self.model.embedding.weight[token_id]))

    def test_generate_is_repeatable(self):
        start = self.ids[:CONTEXT_SIZE]
        sample = generate(self.model, start, length=10)
        self.assertEqual(len(sample), CONTEXT_SIZE + 10)
        self.assertEqual(sample, generate(self.model, start, length=10))


if __name__ == "__main__":
    unittest.main()
