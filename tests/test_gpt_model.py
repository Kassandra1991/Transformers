"""Tests for the small GPT-style transformer."""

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
    from attention_model import causal_mask, generate, train_attention
    from gpt_model import MultiHeadAttention, TransformerBlock, build_gpt_model


@unittest.skipIf(torch is None, "PyTorch is not installed. Use .venv/bin/python.")
class GPTModelTests(unittest.TestCase):
    def setUp(self):
        self.model = build_gpt_model(20, context_size=8, embedding_size=16,
                                     num_heads=4, num_blocks=2)
        generator = torch.Generator().manual_seed(0)
        self.inputs = torch.randint(20, (3, 8), generator=generator)
        self.vectors = torch.randn(3, 8, 16, generator=generator)

    def test_shapes(self):
        self.assertEqual(tuple(self.model(self.inputs).shape), (3, 8, 20))
        self.assertEqual(tuple(self.model(self.inputs[:, :5]).shape), (3, 5, 20))
        block = self.model.blocks[0]
        self.assertEqual(block(self.vectors).shape, self.vectors.shape)

    def test_stack_of_blocks(self):
        self.assertEqual(len(self.model.blocks), 2)
        for block in self.model.blocks:
            self.assertIsInstance(block, TransformerBlock)

    def test_every_head_is_causal(self):
        attention = self.model.blocks[0].attention
        self.assertEqual(len(attention.heads), 4)
        for head in attention.heads:
            output, weights = head(self.vectors)
            self.assertEqual(tuple(output.shape), (3, 8, 4))
            self.assertTrue((weights[:, ~causal_mask(8)] == 0).all())
            sums = weights.sum(dim=-1)
            self.assertTrue(torch.allclose(sums, torch.ones_like(sums)))

    def test_heads_must_divide_embedding(self):
        with self.assertRaises(ValueError):
            MultiHeadAttention(16, 8, num_heads=3)

    def test_residual_connections_keep_the_input(self):
        # With both parts silenced, the block passes its input through.
        block = self.model.blocks[0]
        with torch.no_grad():
            for layer in (block.attention.projection, block.feed_forward.layers[-1]):
                layer.weight.zero_()
                layer.bias.zero_()
            self.assertTrue(torch.allclose(block(self.vectors), self.vectors))

    def test_changing_future_tokens_does_not_change_the_past(self):
        changed = self.inputs.clone()
        changed[:, 5:] = (changed[:, 5:] + 1) % 20
        with torch.no_grad():
            before = self.model(self.inputs)
            after = self.model(changed)
        self.assertTrue(torch.allclose(before[:, :5], after[:, :5], atol=1e-5))
        self.assertFalse(torch.allclose(before[:, 5:], after[:, 5:]))

    def test_training_lowers_loss(self):
        ids = torch.arange(10).repeat(50)
        history = train_attention(self.model, ids, ids, steps=100, report_every=100,
                                  learning_rate=0.01)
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
