"""Tests for the unseen character and the byte-level BPE tokenizer."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from bpe_tokenizer import BPETokenizer, NUM_MERGES, load_text
from byte_bpe_tokenizer import DEMO_SENTENCE, NUM_BYTE_MERGES, ByteBPETokenizer


class UnseenCharacterTests(unittest.TestCase):
    def setUp(self):
        history_path = ROOT / "data" / "england_history.txt"
        self.text = load_text(history_path)
        self.sentence = DEMO_SENTENCE

        self.char_tokenizer = BPETokenizer()
        self.char_tokenizer.train(self.text, NUM_MERGES)

        self.byte_tokenizer = ByteBPETokenizer()
        self.byte_tokenizer.train(self.text, NUM_BYTE_MERGES)

    def test_euro_is_absent_from_training_text(self):
        self.assertNotIn("€", self.text)

    def test_character_bpe_turns_unseen_character_into_unk(self):
        tokens = self.char_tokenizer.encode_tokens(self.sentence)
        self.assertIn("€", tokens)
        decoded = self.char_tokenizer.decode(self.char_tokenizer.encode(self.sentence))
        self.assertIn("<UNK>", decoded)
        self.assertNotEqual(decoded, self.sentence)
        self.assertNotIn("€", decoded)

    def test_byte_bpe_encodes_unseen_character_as_bytes(self):
        euro_bytes = [bytes([value]) for value in "€".encode("utf-8")]
        tokens = self.byte_tokenizer.encode_tokens(self.sentence)
        for piece in euro_bytes:
            self.assertIn(piece, tokens)

        ids = self.byte_tokenizer.encode(self.sentence)
        self.assertEqual(self.byte_tokenizer.decode(ids), self.sentence)
        for value in "€".encode("utf-8"):
            self.assertIn(value, ids)


if __name__ == "__main__":
    unittest.main()
