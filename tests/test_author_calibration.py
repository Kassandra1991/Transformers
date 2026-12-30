"""Tests for the per-model loss correction."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from author_corpus import AUTHORS, BOOKS, clean_book, load_books

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import author_calibration as calibration
    import author_detector as detector


def synthetic_losses(bias, per_author=200):
    """Fake losses: the true author's model is a bit lower, plus a fixed bias."""
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(3).repeat_interleave(per_author)
    losses = 4 + 0.1 * torch.randn(len(labels), 3, generator=generator)
    losses[torch.arange(len(labels)), labels] -= 0.15
    return losses + torch.tensor(bias), labels, labels.clone()


class CalibrationBooksTests(unittest.TestCase):
    def test_one_separate_book_per_author(self):
        for author, books in load_books("calibration").items():
            self.assertEqual(len(books), 1, author)
            self.assertNotIn("gutenberg", books[0][1].lower())
        numbers = [number for _, _, number, _, _ in BOOKS]
        self.assertEqual(len(numbers), len(set(numbers)))

    def test_footnotes_and_editor_note_are_removed(self):
        raw = ("*** START OF X ***\nOnce declared,[1] it was so.\n\n [1] A footnote.\n\n"
               "CHAPTER 2\n\nMore text.\n\n A NOTE ON THE TEXT\n\nEditor words.\n*** END OF X ***")
        self.assertEqual(clean_book(raw, 121, "Once"), "Once declared, it was so.\nMore text.\n")


@unittest.skipIf(torch is None, "PyTorch is not installed. Use .venv/bin/python.")
class CalibrationTests(unittest.TestCase):
    def test_correction_offsets_a_biased_model(self):
        losses, labels, _ = synthetic_losses([0.3, 0.0, 0.0])
        correction = calibration.fit_correction(losses, labels)
        self.assertAlmostEqual(correction.sum().item(), 0.0, places=5)
        # The model with inflated loss gets the largest discount.
        self.assertEqual(correction.argmin().item(), 0)
        self.assertAlmostEqual((correction[1] - correction[0]).item(), 0.3, delta=0.08)

    def test_folds_are_contiguous_parts_of_each_book(self):
        groups = torch.tensor([0] * 4 + [1] * 4)
        self.assertEqual(calibration.fold_ids(groups, 2).tolist(), [0, 0, 1, 1, 0, 0, 1, 1])

    def test_helpful_correction_is_kept(self):
        correction, kept, before, after = calibration.choose_correction(
            *synthetic_losses([0.3, 0.0, 0.0]))
        self.assertTrue(kept)
        self.assertGreater(after, before)
        self.assertGreater(correction.abs().sum().item(), 0)

    def test_useless_correction_is_dropped(self):
        # Every passage is already right, so nothing can improve.
        labels = torch.arange(3).repeat_interleave(20)
        losses = torch.full((60, 3), 4.0)
        losses[torch.arange(60), labels] = 3.0
        correction, kept, _, _ = calibration.choose_correction(losses, labels, labels.clone())
        self.assertFalse(kept)
        self.assertEqual(correction.tolist(), [0.0, 0.0, 0.0])

    def test_prediction_uses_saved_correction(self):
        sizes = {"context_size": 8, "embedding_size": 8, "num_heads": 2, "num_blocks": 1}
        text = "the quick brown fox jumps over the lazy dog " * 5
        tokenizer = detector.train_shared_tokenizer({"x": [text]}, num_merges=5)
        vocab = len(tokenizer.token_to_id)
        models = {a: detector.build_gpt_model(vocab, **sizes) for a in AUTHORS}
        with tempfile.TemporaryDirectory() as folder:
            detector.save_detector(folder, tokenizer, models, sizes)
            self.assertEqual(detector.load_correction(folder), {})
            detector.save_correction(folder, {"dickens": 0.0, "austen": 0.0, "doyle": -5.0})
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                detector.run_prediction(text, folder)
            self.assertIn("Predicted author: Arthur Conan Doyle", output.getvalue())

            # Retraining removes a correction fitted for the old models.
            detector.save_detector(folder, tokenizer, models, sizes)
            self.assertEqual(detector.load_correction(folder), {})


if __name__ == "__main__":
    unittest.main()
