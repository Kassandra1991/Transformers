"""Tests for the faster BPE tokenizer and the overfitting demo."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from bpe_tokenizer import load_text
from fast_bpe_tokenizer import FastByteBPETokenizer, split_into_chunks

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from overfitting_demo import (
        BOOK_PATH,
        TINY_SLICE_CHARS,
        describe,
        prepare_data,
        run_experiment,
        split_text,
        tiny_slice,
    )


class FastBPETests(unittest.TestCase):
    def test_chunks_keep_every_character(self):
        text = "  The king\n\nruled  England. \n"
        self.assertEqual("".join(split_into_chunks(text)), text)

    def test_merge_counts_repeated_chunks(self):
        tokenizer = FastByteBPETokenizer()
        log = tokenizer.train("abab abab ab", num_merges=1)
        self.assertEqual(log[0]["pair"], (b"a", b"b"))
        self.assertEqual(log[0]["count"], 5)

    def test_merges_stay_inside_chunks(self):
        tokenizer = FastByteBPETokenizer()
        log = tokenizer.train("one two one two one two", num_merges=20)
        for item in log:
            self.assertNotIn(b" ", item["new_token"][1:])

    def test_round_trip(self):
        tokenizer = FastByteBPETokenizer()
        tokenizer.train(load_text(ROOT / "data" / "england_history.txt"), num_merges=30)
        text = "Harold became king €\n\n  in 1066."
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)


@unittest.skipIf(torch is None, "PyTorch is not installed. Use .venv/bin/python.")
class OverfittingDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = load_text(BOOK_PATH)

    def test_book_has_no_gutenberg_header_or_footer(self):
        self.assertGreater(len(self.book), 500_000)
        self.assertNotIn("gutenberg", self.book.lower())

    def test_split_is_contiguous(self):
        train_text, val_text = split_text(self.book)
        self.assertEqual(train_text + val_text, self.book)
        self.assertAlmostEqual(len(train_text) / len(self.book), 0.9, delta=0.01)

    def test_tiny_slice_comes_from_train_part(self):
        train_text, _ = split_text(self.book)
        piece = tiny_slice(train_text)
        self.assertEqual(len(piece), TINY_SLICE_CHARS)
        self.assertIn(piece, train_text)

    def test_tokenizer_learns_only_from_train_part(self):
        # "zq" appears only in the validation part, but very often there.
        text = "king " * 200 + "\n\n" + "zq" * 50
        tokenizer, train_text, val_text = prepare_data(text, num_merges=10)
        self.assertNotIn("z", train_text)
        self.assertIn("z", val_text)
        self.assertIn(b"king", tokenizer.token_to_id)
        self.assertNotIn(b"zq", tokenizer.token_to_id)

    def test_tiny_data_overfits(self):
        train_text, val_text = split_text(self.book)
        tokenizer = FastByteBPETokenizer()
        tokenizer.train(train_text[:50_000], num_merges=50)
        history = run_experiment(
            len(tokenizer.token_to_id),
            tokenizer.encode(tiny_slice(train_text, 1000)),
            tokenizer.encode(val_text[:5000]),
            steps=200,
            report_every=100,
            learning_rate=0.02,
        )
        self.assertEqual([row[0] for row in history], [0, 100, 200])
        _, train_start, val_start = history[0]
        _, train_end, val_end = history[-1]
        self.assertLess(train_end, train_start / 2)
        self.assertGreater(val_end, val_start)
        self.assertTrue(describe(history).startswith("overfitting"))


if __name__ == "__main__":
    unittest.main()
