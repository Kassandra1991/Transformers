"""Tests for the hand-written BPE tokenizer."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from bpe_tokenizer import BPETokenizer, NUM_MERGES, load_text


class BPETokenizerTests(unittest.TestCase):
    def setUp(self):
        history_path = ROOT / "data" / "england_history.txt"
        self.text = load_text(history_path)
        self.tokenizer = BPETokenizer()
        self.tokenizer.train(self.text, NUM_MERGES)

    def test_first_merge_joins_most_frequent_pair(self):
        # The first merge must store the pair that appeared most often.
        first = self.tokenizer.merge_log[0]
        self.assertEqual(first["pair"], ("d", " "))
        self.assertEqual(first["new_token"], "d ")
        self.assertGreater(first["count"], 1)
        self.assertIn("d ", self.tokenizer.token_to_id)

    def test_encode_known_sentence(self):
        ids = self.tokenizer.encode("Harold became king")
        self.assertTrue(ids)
        self.assertTrue(all(isinstance(token_id, int) for token_id in ids))
        # Every piece of a sentence from known characters must have an id.
        for token in self.tokenizer.encode_tokens("Harold became king"):
            self.assertIn(token, self.tokenizer.token_to_id)

    def test_decode_restores_text(self):
        sentence = "Harold became king"
        ids = self.tokenizer.encode(sentence)
        self.assertEqual(self.tokenizer.decode(ids), sentence)

    def test_unseen_word_splits_into_pieces(self):
        # "kingdom" is not a word in the training text.
        self.assertNotIn("kingdom", self.text.split())
        tokens = self.tokenizer.encode_tokens("kingdom")
        self.assertGreater(len(tokens), 1)
        self.assertNotIn("kingdom", tokens)
        self.assertNotIn(BPETokenizer.UNK, tokens)
        for token in tokens:
            self.assertIn(token, self.tokenizer.token_to_id)
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode("kingdom")), "kingdom")


if __name__ == "__main__":
    unittest.main()
