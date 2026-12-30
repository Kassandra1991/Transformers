"""Tests for the comparison on fresh books."""

import contextlib
import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from author_corpus import AUTHORS, BOOKS, FRESH_EXCERPTS, book_path, clean_book, excerpts, load_books

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import author_detector as detector
    import author_fresh_test as fresh


def gutenberg(body):
    return f"*** START OF X ***\n{body}\n*** END OF X ***"


def shingles(text, size=12, step=1):
    words = text.lower().split()
    return {" ".join(words[i:i + size]) for i in range(0, len(words) - size, step)}


class FreshBooksTests(unittest.TestCase):
    def test_ten_books_each_for_dickens_and_doyle(self):
        counts = {author: len(books) for author, books in load_books("fresh").items()}
        self.assertEqual(counts, {"dickens": 10, "austen": 0, "doyle": 10})

    def test_books_are_the_ones_fixed_in_advance(self):
        digest = hashlib.sha256()
        for path in sorted(book_path(a, s, t) for a, s, _, t, _ in BOOKS if s == "fresh"):
            digest.update(path.read_bytes())
        self.assertEqual(digest.hexdigest(),
                         "f688c49573e546f9600649d6abc88183a76723a47a9e9aeb6b76b4a4ca19fded")

    def test_no_overlap_with_other_books(self):
        titles = [title for _, _, _, title, _ in BOOKS]
        self.assertEqual(len(titles), len(set(titles)))
        seen = set()
        for split in ("train", "test", "calibration", "extra"):
            for books in load_books(split).values():
                for _, text in books:
                    seen |= shingles(text, step=20)
        for books in load_books("fresh").values():
            for title, text in books:
                self.assertFalse(seen & shingles(text), title)
                seen |= shingles(text, step=20)

    def test_books_are_clean_and_avoid_known_characters(self):
        for books in load_books("fresh").values():
            for title, text in books:
                self.assertEqual(len(text.strip().split("\n\n")), FRESH_EXCERPTS, title)
                self.assertFalse(set('“”‘’—_"') & set(text), title)
                for word in ("Gutenberg", "Sherlock", "Challenger", "Appendix"):
                    self.assertNotIn(word, text, title)

    def test_excerpts_cover_the_whole_book(self):
        self.assertEqual(excerpts("abcdefghijkl", count=3, size=2), "ab\n\nef\n\nij\n")
        with self.assertRaises(ValueError):
            excerpts("abc", count=3, size=2)

    def test_cleaning_of_fresh_books(self):
        with mock.patch("author_corpus.excerpts", lambda text: text):
            body = ("Once[1] it <i>was</i> so. (Note A, Appendix)\n\n[Footnote 1: A note.]\n\n"
                    "CHAPTER TWENTY-ONE\n\nA Long Title\n\nMore text.")
            self.assertEqual(clean_book(gutenberg(body), 968, "Once"), "Once it was so.\nMore text.\n")
            body = ("Once.\n\nTHE MAN FROM ARCHANGEL.\n\nReused.\n\nTHAT LITTLE SQUARE BOX.\n\nKept.\n\n"
                    "CYPRIAN OVERBECK WELLS--A MOSAIC.\n\nParody.\n\nJOHN BARRINGTON COWLES.\n\nLast.")
            self.assertEqual(clean_book(gutenberg(body), 294, "Once"), "Once.\nKept.\nLast.\n")


@unittest.skipIf(torch is None, "PyTorch is not installed. Use .venv/bin/python.")
class FreshTestTests(unittest.TestCase):
    def test_criterion_is_the_one_fixed_in_advance(self):
        self.assertEqual((fresh.MIN_GAIN, fresh.MAX_P), (0.02, 0.05))

    def test_sign_flip_test(self):
        self.assertEqual(fresh.sign_flip_p([0, 0, 0]), 1.0)
        self.assertAlmostEqual(fresh.sign_flip_p([3] * 6), 2 / 64)
        self.assertAlmostEqual(fresh.sign_flip_p([-3] * 6), 2 / 64)
        self.assertEqual(fresh.sign_flip_p([5, -5]), 1.0)

    def test_summary_counts_books(self):
        summary = fresh.summarize([10, 10, -5, 5], 100)
        self.assertAlmostEqual(summary["gain"], 0.05)
        self.assertEqual((summary["wins"], summary["losses"], summary["ties"]), (3, 1, 0))

    def test_success_needs_both_conditions(self):
        self.assertTrue(fresh.is_success(fresh.summarize([5] * 10, 100)))
        self.assertFalse(fresh.is_success(fresh.summarize([1] * 10, 100)))  # too small
        self.assertFalse(fresh.is_success(fresh.summarize([30, 30, -1], 100)))  # too unsure
        self.assertFalse(fresh.is_success(fresh.summarize([-5] * 10, 100)))

    def run_main(self, old, new):
        sizes = {"context_size": 8, "embedding_size": 8, "num_heads": 2, "num_blocks": 1}
        tokenizer = detector.train_shared_tokenizer({"x": ["some text here " * 20]}, num_merges=3)
        models = {a: detector.build_gpt_model(len(tokenizer.token_to_id), **sizes) for a in AUTHORS}
        books = {"dickens": [(f"Book {i}", "text") for i in range(len(old[0]))], "austen": []}
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a", Path(folder) / "b"
            for path in (a, b):
                detector.save_detector(path, tokenizer, models, sizes)
            detector.save_correction(a, {"dickens": -0.1, "austen": 0.0, "doyle": 0.1})
            detector.save_correction(b, {})
            before = {p: p.read_bytes() for p in Path(folder).rglob("*.*")}
            with mock.patch.multiple(detector, CHECKPOINT_DIR=a, DIVERSE_DIR=b), \
                    mock.patch.object(fresh, "load_books", return_value=books), \
                    mock.patch.object(fresh, "book_passages", return_value=torch.zeros(100, 2)), \
                    mock.patch.object(fresh, "correct_counts", side_effect=[old, new]) as counts, \
                    contextlib.redirect_stdout(output):
                fresh.main()
            self.assertEqual(before, {p: p.read_bytes() for p in Path(folder).rglob("*.*")})
            self.assertAlmostEqual(counts.call_args_list[0].args[2][0].item(), -0.1, places=5)
            self.assertEqual(counts.call_args_list[1].args[2].tolist(), [0.0, 0.0, 0.0])
        return output.getvalue()

    def test_only_the_configured_comparison_decides(self):
        low, high = [50] * 10, [60] * 10
        # Each pair is (raw, configured).
        self.assertIn("Keep the diverse detector", self.run_main((high, low), (low, high)))
        self.assertIn("Keep the old detector", self.run_main((low, high), (high, low)))

    def test_scoring_uses_the_correction(self):
        passages = torch.zeros(4, 3, dtype=torch.long)
        losses = {"dickens": 3.0, "austen": 4.0, "doyle": 2.9}
        with mock.patch.object(detector, "passage_losses",
                               lambda model, _: torch.full((4,), losses[model])):
            result = fresh.correct_counts(None, {a: a for a in AUTHORS},
                                          torch.tensor([-0.2, 0.0, 0.0]), [(0, passages)])
        self.assertEqual(result, ([0], [4]))

    def test_passages_come_from_every_excerpt(self):
        class Fake:
            def encode(self, text):
                return [int(text)] * 2500
        passages = fresh.book_passages(Fake(), "1\n\n2\n")
        self.assertEqual(len(passages), 2 * fresh.PASSAGES_PER_EXCERPT)
        self.assertEqual(set(passages[:, 0].tolist()), {1, 2})


if __name__ == "__main__":
    unittest.main()
