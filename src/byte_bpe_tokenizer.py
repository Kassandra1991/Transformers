"""A tiny byte-level BPE tokenizer written by hand.

The initial vocabulary is the 256 possible bytes. Any text can be written
as bytes, so an unseen character becomes bytes instead of <UNK>.

This file does not use an external tokenizer library.
"""

from collections import Counter
from pathlib import Path

from bpe_tokenizer import BPETokenizer, NUM_MERGES, load_text, repo_root


# A few merges are enough to show that training still works on bytes.
NUM_BYTE_MERGES = 8

# The euro sign is absent from england_history.txt.
DEMO_SENTENCE = "Harold became king €"


class ByteBPETokenizer:
    """Learn frequent byte pairs. The base vocabulary is every byte 0..255."""

    def __init__(self):
        self.merges = []
        self.token_to_id = {}
        self.id_to_token = {}
        self.next_id = 256
        self.merge_log = []
        # Bytes cover every text, so the base ids are fixed before training.
        for value in range(256):
            token = bytes([value])
            self.token_to_id[token] = value
            self.id_to_token[value] = token

    def _add_token(self, token):
        """Give a merged token the next id if it is new."""
        if token not in self.token_to_id:
            self.token_to_id[token] = self.next_id
            self.id_to_token[self.next_id] = token
            self.next_id += 1

    def _pair_counts(self, tokens):
        """Count every adjacent pair in a token list."""
        counts = Counter()
        for left, right in zip(tokens, tokens[1:]):
            counts[(left, right)] += 1
        return counts

    def _merge_pair(self, tokens, pair):
        """Replace each non-overlapping occurrence of pair with one token."""
        left, right = pair
        merged = left + right
        result = []
        index = 0
        while index < len(tokens):
            if (
                index < len(tokens) - 1
                and tokens[index] == left
                and tokens[index + 1] == right
            ):
                result.append(merged)
                index += 2
            else:
                result.append(tokens[index])
                index += 1
        return result

    def train(self, text, num_merges=NUM_BYTE_MERGES):
        """Start from UTF-8 bytes and learn a few merges."""
        tokens = [bytes([value]) for value in text.encode("utf-8")]
        self.merges = []
        self.merge_log = []

        for step in range(1, num_merges + 1):
            counts = self._pair_counts(tokens)
            if not counts:
                break

            pair, count = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
            new_token = pair[0] + pair[1]
            self.merges.append(pair)
            self._add_token(new_token)
            tokens = self._merge_pair(tokens, pair)
            self.merge_log.append(
                {
                    "step": step,
                    "pair": pair,
                    "new_token": new_token,
                    "count": count,
                }
            )

        return self.merge_log

    def encode_tokens(self, text):
        """Turn text into UTF-8 bytes, then apply the learned merges."""
        tokens = [bytes([value]) for value in text.encode("utf-8")]
        for pair in self.merges:
            tokens = self._merge_pair(tokens, pair)
        return tokens

    def encode(self, text):
        """Turn text into ids. Every byte already has an id, so nothing is <UNK>."""
        return [self.token_to_id[token] for token in self.encode_tokens(text)]

    def decode(self, ids):
        """Join byte pieces and read them back as UTF-8 text."""
        raw = b"".join(self.id_to_token[token_id] for token_id in ids)
        return raw.decode("utf-8")


def run_demo():
    """Compare character BPE and byte BPE on a sentence with an unseen character."""
    history_path = repo_root() / "data" / "england_history.txt"
    text = load_text(history_path)
    sentence = DEMO_SENTENCE

    print("sentence:", sentence)
    print("unseen character: €")
    print("€ is in training text:", "€" in text)
    print()

    char_tokenizer = BPETokenizer()
    char_tokenizer.train(text, NUM_MERGES)
    char_tokens = char_tokenizer.encode_tokens(sentence)
    char_ids = char_tokenizer.encode(sentence)
    char_decoded = char_tokenizer.decode(char_ids)

    print("character-level BPE")
    print("tokens:", char_tokens)
    print("ids:", char_ids)
    print("decode:", char_decoded)
    if char_decoded != sentence:
        print("failure: character BPE could not restore the sentence")
        print("because € was not in the training characters, it became <UNK>.")
    print()

    byte_tokenizer = ByteBPETokenizer()
    byte_tokenizer.train(text, NUM_BYTE_MERGES)
    byte_tokens = byte_tokenizer.encode_tokens(sentence)
    byte_ids = byte_tokenizer.encode(sentence)
    byte_decoded = byte_tokenizer.decode(byte_ids)
    euro_bytes = list("€".encode("utf-8"))

    print("byte-level BPE")
    print("base vocabulary size: 256 bytes")
    print("merges:", NUM_BYTE_MERGES)
    print("tokens:", byte_tokens)
    print("ids:", byte_ids)
    print("decode:", byte_decoded)
    print("€ as UTF-8 bytes:", euro_bytes)
    print("those byte ids are in the encoding:", all(value in byte_ids for value in euro_bytes))
    if byte_decoded == sentence:
        print("success: byte BPE restored the sentence")
        print("the unseen character € became the bytes", euro_bytes)


if __name__ == "__main__":
    run_demo()
