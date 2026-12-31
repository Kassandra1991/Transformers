"""Tests for the overlapping-window comparison."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from author_corpus import AUTHORS

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import author_detector as detector
    import author_overlap_test as overlap


@unittest.skipIf(torch is None, "PyTorch is not installed. Use .venv/bin/python.")
class OverlapTestTests(unittest.TestCase):
    def test_window_step_and_criterion_are_the_ones_fixed_in_advance(self):
        self.assertEqual(overlap.WINDOW_STEP, 16)
        self.assertEqual(detector.WINDOW_STEP, 16)
        self.assertEqual((overlap.MIN_GAIN, overlap.MAX_P), (0.02, 0.05))
        self.assertEqual(overlap.DEMO_TARGET, 33)

    def test_success_needs_both_conditions(self):
        self.assertTrue(overlap.is_success({"gain": 0.03, "p": 0.01}))
        self.assertFalse(overlap.is_success({"gain": 0.01, "p": 0.01}))
        self.assertFalse(overlap.is_success({"gain": 0.03, "p": 0.06}))
        self.assertFalse(overlap.is_success({"gain": -0.03, "p": 0.01}))

    def test_context_demo_shows_the_text_before_the_window(self):
        class Fake:
            def decode(self, ids):
                return "".join(chr(65 + i) for i in ids)

        ids = list(range(40))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            overlap.print_context_demo(Fake(), ids)
        text = output.getvalue()
        self.assertIn("Current windows, step 32", text)
        self.assertIn("Overlapping windows, step 16", text)
        self.assertIn("the model sees 1 token(s)", text)
        self.assertIn("the model sees 17 token(s)", text)
        self.assertIn("score this token with the text just before its window", text)

    def test_scoring_uses_the_requested_stride_and_the_correction(self):
        passages = torch.zeros(4, 3, dtype=torch.long)
        seen = []

        def fake_losses(model, _, stride=None):
            seen.append(stride)
            return torch.full((4,), {"dickens": 3.0, "austen": 4.0, "doyle": 2.9}[model])

        with mock.patch.object(detector, "passage_losses", fake_losses):
            result = overlap.book_correct_counts(
                {a: a for a in AUTHORS}, torch.tensor([-0.2, 0.0, 0.0]),
                [(0, passages)], stride=16)
        self.assertEqual(result, [4])
        self.assertEqual(seen, [16, 16, 16])

    def run_main(self, current, changed):
        sizes = {"context_size": 32, "embedding_size": 8, "num_heads": 2, "num_blocks": 1}
        tokenizer = detector.train_shared_tokenizer({"x": ["some text here " * 20]}, num_merges=3)
        models = {a: detector.build_gpt_model(len(tokenizer.token_to_id), **sizes) for a in AUTHORS}
        books = {"dickens": [(f"Book {i}", "word " * 40) for i in range(len(current))],
                 "austen": [], "doyle": []}
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            detector.save_detector(path, tokenizer, models, sizes)
            detector.save_correction(path, {"dickens": -0.1, "austen": 0.0, "doyle": 0.1})
            before = {p: p.read_bytes() for p in path.rglob("*.*")}
            with mock.patch.object(detector, "CHECKPOINT_DIR", path), \
                    mock.patch.object(overlap, "load_books", return_value=books), \
                    mock.patch("author_fresh_test.book_passages", return_value=torch.zeros(100, 2)), \
                    mock.patch.object(overlap, "book_correct_counts", side_effect=[current, changed]), \
                    mock.patch.object(overlap, "print_context_demo"), \
                    contextlib.redirect_stdout(output):
                overlap.main()
            self.assertEqual(before, {p: p.read_bytes() for p in path.rglob("*.*")})
        return output.getvalue()

    def test_only_the_fixed_criterion_decides(self):
        low, high = [50] * 10, [60] * 10
        kept = self.run_main(low, high)
        self.assertIn("Window step, fixed in advance: 16", kept)
        self.assertIn("Keep overlapping windows", kept)
        self.assertIn("Keep the current windows", self.run_main(high, low))


if __name__ == "__main__":
    unittest.main()
