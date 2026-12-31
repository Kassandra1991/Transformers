"""Tests for the wider mix of training books."""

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

from author_corpus import AUTHORS, BOOKS, EXTRA_CHARS, book_path, clean_book, load_books

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import author_calibration as calibration
    import author_detector as detector
    import author_diversity as diversity


def gutenberg(body):
    return f"*** START OF X ***\n{body}\n*** END OF X ***"


def shingles(text, size=12, step=50):
    words = text.lower().split()
    return {" ".join(words[i:i + size]) for i in range(0, len(words) - size, step)}


class ExtraBooksTests(unittest.TestCase):
    def test_every_author_gets_extra_books(self):
        for author, books in load_books("extra").items():
            self.assertGreaterEqual(len(books), 2, author)

    def test_extra_doyle_books_are_not_holmes(self):
        for title, text in load_books("extra")["doyle"]:
            self.assertNotIn("Sherlock", text, title)
            self.assertNotIn("Challenger", text, title)

    def test_extra_books_are_clean_and_capped(self):
        for books in load_books("extra").values():
            for title, text in books:
                self.assertLessEqual(len(text), EXTRA_CHARS, title)
                self.assertNotIn("gutenberg", text.lower(), title)
                self.assertFalse(set('“”‘’—_"') & set(text), title)

    def test_extra_cleaning(self):
        body = ("Once it was so.[1]\n\n[1] A footnote\nover two lines.\n\n"
                "LETTER the second\n\nIV\n\nMore text.")
        self.assertEqual(clean_book(gutenberg(body), 580, "Once"), "Once it was so.\nMore text.\n")
        long_body = "Once.\n\n" + "\n\n".join(["word " * 200] * 300)
        cleaned = clean_book(gutenberg(long_body), 580, "Once")
        self.assertLessEqual(len(cleaned), EXTRA_CHARS)
        self.assertTrue(cleaned.endswith("word\n"))

    def test_test_books_are_unchanged(self):
        # Earlier results were measured on exactly these files.
        books = [b for b in BOOKS if b[1] == "test"]
        self.assertEqual([b[2] for b in books], [98, 786, 1342, 105, 2852, 139])
        digest = hashlib.sha256()
        for path in sorted(book_path(a, s, t) for a, s, _, t, _ in books):
            digest.update(path.read_bytes())
        self.assertEqual(digest.hexdigest(),
                         "54e2241573e37ef9f66e09c22464ab48cf5651a2e25795b0d7f0bba84fe0b4db")

    def test_extra_books_do_not_copy_held_out_text(self):
        held_out = set()
        for split in ("test", "calibration"):
            for books in load_books(split).values():
                for _, text in books:
                    held_out |= shingles(text)
        for books in load_books("extra").values():
            for title, text in books:
                self.assertFalse(held_out & shingles(text, step=1), title)


@unittest.skipIf(torch is None, "PyTorch is not installed. Use .venv/bin/python.")
class DiversityTests(unittest.TestCase):
    SIZES = {"context_size": 8, "embedding_size": 8, "num_heads": 2, "num_blocks": 1}
    TEXT = {
        "dickens": "fog fog everywhere fog up the river " * 60,
        "austen": "a ball and a dance at the manor house " * 60,
        "doyle": "the case is a curious one my dear fellow " * 60,
    }

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = detector.train_shared_tokenizer(
            {a: [t] for a, t in cls.TEXT.items()}, num_merges=10)
        cls.vocab = len(cls.tokenizer.token_to_id)
        cls.models = {a: detector.train_author_model(
            cls.vocab, torch.tensor(cls.tokenizer.encode(t)), steps=1, **cls.SIZES)
            for a, t in cls.TEXT.items()}

    def books(self, split):
        return {a: [(f"{split} {a}", t)] for a, t in self.TEXT.items()}

    def test_allocate_shares_evenly(self):
        self.assertEqual(diversity.allocate([100, 100, 100], 90), [30, 30, 30])
        self.assertEqual(sum(diversity.allocate([200] * 7, 1000)), 1000)

    def test_allocate_moves_a_short_books_share(self):
        self.assertEqual(diversity.allocate([100, 10, 100], 90), [40, 10, 40])
        with self.assertRaises(ValueError):
            diversity.allocate([10, 10], 30)

    def test_mixed_data_is_balanced(self):
        books = {"a": [("1", self.TEXT["dickens"]), ("2", "short text")],
                 "b": [("3", self.TEXT["austen"])]}
        mixed, used = diversity.mixed_training_ids(self.tokenizer, books, 300)
        self.assertEqual([len(ids) for ids in mixed.values()], [300, 300])
        self.assertEqual(sum(used["a"]), 300)
        short = self.tokenizer.encode("short text")
        self.assertEqual(mixed["a"][-len(short):].tolist(), short)

    def test_mix_uses_only_training_books(self):
        titles = {t for items in diversity.diverse_books().values() for t, _ in items}
        self.assertEqual(titles, {b[3] for b in BOOKS if b[1] in ("train", "extra")})

    def test_lowest_loss_counts_as_right(self):
        result = {"raw": torch.tensor([[1.0, 2.0], [1.0, 2.0]]), "labels": torch.tensor([0, 1])}
        self.assertEqual(diversity.right(result, "raw").tolist(), [True, False])

    def test_mcnemar(self):
        yes, no = torch.ones(10, dtype=torch.bool), torch.zeros(10, dtype=torch.bool)
        self.assertEqual(diversity.mcnemar_p(yes, yes), 1.0)
        self.assertAlmostEqual(diversity.mcnemar_p(no, yes), 2 / 1024)
        mixed = torch.tensor([True, False])
        self.assertEqual(diversity.mcnemar_p(mixed, ~mixed), 1.0)

    def test_seed_changes_the_model(self):
        ids = torch.tensor(self.tokenizer.encode(self.TEXT["doyle"]))

        def weights(seed):
            model = detector.train_author_model(self.vocab, ids, steps=1, seed=seed, **self.SIZES)
            return next(model.parameters()).detach()

        self.assertTrue(torch.equal(weights(7), weights(7)))
        self.assertFalse(torch.equal(weights(7), weights(8)))

    def test_run_keeps_old_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            old, new = Path(folder) / "old", Path(folder) / "new"
            detector.save_detector(old, self.tokenizer, self.models, self.SIZES)
            detector.save_correction(old, {"dickens": 0.1, "austen": 0.0, "doyle": -0.1})
            before = {p.name: p.read_bytes() for p in old.iterdir()}
            output = io.StringIO()
            with mock.patch.multiple(detector, CHECKPOINT_DIR=old, DIVERSE_DIR=new,
                                     CONTEXT_SIZE=8, EMBEDDING_SIZE=8, NUM_HEADS=2,
                                     NUM_BLOCKS=1, PASSAGES_PER_BOOK=10), \
                    mock.patch.object(calibration, "CALIBRATION_PASSAGES", 10), \
                    mock.patch.object(calibration, "load_books", self.books), \
                    mock.patch.object(diversity, "load_books", self.books), \
                    mock.patch.object(diversity, "train_all", return_value=self.models) as train, \
                    contextlib.redirect_stdout(output):
                diversity.main(["--extra-seeds", "1"])
                self.assertEqual(train.call_count, 3)
                diversity.main(["--reuse"])
                self.assertEqual(train.call_count, 3)
            self.assertEqual(before, {p.name: p.read_bytes() for p in old.iterdir()})
            self.assertTrue((new / "dickens.pt").exists())
            self.assertTrue((new / "correction.json").exists())
            self.assertIn("Mean over 2 seeds", output.getvalue())

    def test_predict_flag_chooses_the_folder(self):
        with mock.patch.object(detector, "run_prediction") as run:
            detector.main(["predict", "text"])
            run.assert_called_with("text", detector.CHECKPOINT_DIR, overlap=False)
            detector.main(["predict", "--diverse", "text"])
            run.assert_called_with("text", detector.DIVERSE_DIR, overlap=False)
            detector.main(["predict", "--overlap", "text"])
            run.assert_called_with("text", detector.CHECKPOINT_DIR, overlap=True)
        self.assertNotEqual(detector.CHECKPOINT_DIR, detector.DIVERSE_DIR)


if __name__ == "__main__":
    unittest.main()
