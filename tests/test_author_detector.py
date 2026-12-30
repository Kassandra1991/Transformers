"""Tests for the author corpus and the author detector."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from author_corpus import AUTHORS, BOOKS, clean_book, load_books, normalize, strip_boilerplate

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import author_detector as detector


def gutenberg(body):
    return ("License header\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n"
            f"{body}\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\nLicense footer\n")


class CorpusTests(unittest.TestCase):
    def test_boilerplate_is_removed(self):
        self.assertEqual(strip_boilerplate(gutenberg("Story.")), "Story.")
        with self.assertRaises(ValueError):
            strip_boilerplate("no markers here")

    def test_editions_normalize_to_the_same_text(self):
        first = "“It’s late,” she said—very _late_.  Café…"
        second = "'It's late,' she said -- very late. Cafe..."
        self.assertEqual(normalize(first), normalize(second))
        self.assertEqual(normalize(normalize(first)), normalize(first))

    def test_clean_book_drops_front_matter_and_headings(self):
        body = ("Title\n\nby Someone\n\nCHAPTER I.\n\nOnce upon a\ntime.\n\n"
                "[Illustration: [_Copyright 1894_]]\n\nCHAPTER II.\n\nThe story went on.\n\nFINIS")
        self.assertEqual(clean_book(gutenberg(body), 0, "Once upon"),
                         "Once upon a time.\nThe story went on.\n")

    def test_test_books_are_separate_from_train_books(self):
        numbers = [number for _, _, number, _, _ in BOOKS]
        self.assertEqual(len(numbers), len(set(numbers)))
        for author in AUTHORS:
            splits = [split for a, split, *_ in BOOKS if a == author]
            self.assertGreaterEqual(splits.count("train"), 2)
            self.assertGreaterEqual(splits.count("test"), 2)

    def test_stored_books_are_clean(self):
        for split in ("train", "test"):
            for books in load_books(split).values():
                for title, text in books:
                    self.assertNotIn("gutenberg", text.lower(), title)
                    self.assertFalse(set('“”‘’—_"') & set(text), title)


@unittest.skipIf(torch is None, "PyTorch is not installed. Use .venv/bin/python.")
class DetectorTests(unittest.TestCase):
    SIZES = {"context_size": 8, "embedding_size": 16, "num_heads": 2, "num_blocks": 1}
    TEXTS = {
        "dickens": ["fog fog everywhere fog up the river " * 30],
        "austen": ["a ball and a dance at the manor house " * 30],
        "doyle": ["the case is a curious one my dear fellow " * 30],
    }

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = detector.train_shared_tokenizer(cls.TEXTS, num_merges=30)
        cls.ids = detector.encode_equally(cls.tokenizer, cls.TEXTS)
        vocab = len(cls.tokenizer.token_to_id)
        cls.models = {a: detector.train_author_model(vocab, ids, steps=60, **cls.SIZES)
                      for a, ids in cls.ids.items()}

    def test_every_author_gets_equal_data(self):
        self.assertEqual(len({len(ids) for ids in self.ids.values()}), 1)
        sliced = detector.equal_slices({"x": [("t", "abcdef")]}, chars_per_book=3)
        self.assertEqual(sliced, {"x": ["abc"]})

    def test_passages_do_not_overlap(self):
        passages = detector.sample_passages(list(range(100)), length=10, count=5)
        self.assertEqual([p[0] for p in passages], [0, 20, 40, 60, 80])
        self.assertEqual(len(detector.sample_passages(list(range(25)), 10, 5)), 2)

    def test_loss_covers_every_token_after_the_first(self):
        ids = self.ids["austen"][:21]  # 20 predictions: windows of 8, 8, and 4
        model = self.models["austen"]
        with torch.no_grad():
            parts = []
            for start in (0, 8, 16):
                window = ids[start:start + 9]
                scores = model(window[None, :-1])[0]
                parts.append(torch.nn.functional.cross_entropy(scores, window[1:], reduction="sum"))
        expected = (sum(parts) / 20).item()
        self.assertAlmostEqual(detector.passage_losses(model, ids[None])[0].item(), expected, places=4)

    def test_lowest_loss_wins(self):
        self.assertEqual(detector.predict({"a": 3.0, "b": 2.0, "c": 2.5}), "b")
        for author, texts in self.TEXTS.items():
            losses, _ = detector.score_text(self.tokenizer, self.models, texts[0][:300])
            self.assertEqual(detector.predict(losses), author)

    def test_baseline_prefers_familiar_tokens(self):
        vocab = len(self.tokenizer.token_to_id)
        passage = self.ids["doyle"][None, :50]
        losses = {a: detector.unigram_losses(detector.unigram_model(ids, vocab), passage)[0].item()
                  for a, ids in self.ids.items()}
        self.assertEqual(detector.predict(losses), "doyle")

    def test_metrics(self):
        actual, guessed = ["a", "a", "b", "b"], ["a", "b", "b", "b"]
        self.assertEqual(detector.accuracy(actual, guessed), 0.75)
        self.assertEqual(detector.confusion_matrix(actual, guessed, ["a", "b"]),
                         {"a": {"a": 1, "b": 1}, "b": {"a": 0, "b": 2}})

    def test_save_load_and_cli(self):
        text = self.TEXTS["austen"][0][:300]
        with tempfile.TemporaryDirectory() as folder:
            detector.save_detector(folder, self.tokenizer, self.models, self.SIZES)
            tokenizer, models = detector.load_detector(folder)
            self.assertEqual(tokenizer.encode(text), self.tokenizer.encode(text))
            before, _ = detector.score_text(self.tokenizer, self.models, text)
            after, _ = detector.score_text(tokenizer, models, text)
            self.assertEqual(before, after)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                detector.run_prediction(text, folder)
            self.assertIn("Predicted author: Jane Austen", output.getvalue())

    def test_short_passage_and_missing_checkpoint(self):
        with self.assertRaises(ValueError):
            detector.score_text(self.tokenizer, self.models, "Hello")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(SystemExit):
                detector.run_prediction("some text", folder)


if __name__ == "__main__":
    unittest.main()
