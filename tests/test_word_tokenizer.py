"""Tests for the hand-written word tokenizer."""

import sys
import unittest
from pathlib import Path

# Allow importing src/word_tokenizer.py when tests run from the repo root.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from word_tokenizer import Vocabulary, load_text


class WordTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.vocab = Vocabulary()
        self.vocab.build("The cat sat")

    def test_encode_known_words(self):
        # "The", "cat", and "sat" were added in that order, so they get ids 1, 2, 3.
        self.assertEqual(self.vocab.encode("The cat sat"), [1, 2, 3])

    def test_decode_known_ids(self):
        self.assertEqual(self.vocab.decode([1, 2, 3]), "The cat sat")

    def test_unknown_word_becomes_unk(self):
        # "dog" was never added. It becomes <UNK> (id 0) and cannot be restored.
        encoded = self.vocab.encode("The dog sat")
        self.assertEqual(encoded, [1, 0, 3])
        self.assertEqual(self.vocab.decode(encoded), "The <UNK> sat")
        self.assertNotIn("dog", self.vocab.decode(encoded))


class HistoryVocabularyTests(unittest.TestCase):
    def setUp(self):
        history_path = ROOT / "data" / "england_history.txt"
        self.vocab = Vocabulary()
        self.vocab.build(load_text(history_path))

    def test_word_from_file_is_known(self):
        # "Harold" appears in the history file, so it must have a real id.
        self.assertIn("Harold", self.vocab.word_to_id)
        self.assertNotEqual(self.vocab.encode("Harold"), [Vocabulary.UNK_ID])

    def test_made_up_word_is_unk(self):
        # "zorblax" is not in the history file, so it becomes <UNK>.
        self.assertNotIn("zorblax", self.vocab.word_to_id)
        self.assertEqual(self.vocab.encode("zorblax"), [Vocabulary.UNK_ID])
        self.assertEqual(self.vocab.decode(self.vocab.encode("zorblax")), "<UNK>")


if __name__ == "__main__":
    unittest.main()
