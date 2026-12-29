"""A tiny BPE tokenizer written by hand.

BPE means byte pair encoding. This version starts from characters, then
merges the most frequent adjacent pair again and again.

This file does not use an external tokenizer library.
"""

from collections import Counter
from pathlib import Path


# A small fixed number of merges keeps the demo short enough to read.
NUM_MERGES = 12


class BPETokenizer:
    """Learn frequent character pairs and turn text into ids."""

    UNK = "<UNK>"

    def __init__(self):
        self.merges = []
        self.token_to_id = {}
        self.id_to_token = {}
        self.next_id = 0
        self.merge_log = []

    def _add_token(self, token):
        """Give a token the next id if it is new."""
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

    def train(self, text, num_merges=NUM_MERGES):
        """Start from characters and learn a fixed number of merges.

        The most frequent pair wins. If two pairs have the same count, the
        alphabetically smaller pair is chosen so training stays repeatable.
        """
        # Base vocabulary: every character seen in the training text.
        for char in sorted(set(text)):
            self._add_token(char)

        tokens = list(text)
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
        """Split text into characters, then apply the learned merges in order."""
        tokens = list(text)
        for pair in self.merges:
            tokens = self._merge_pair(tokens, pair)
        return tokens

    def encode(self, text):
        """Turn text into a list of ids.

        An unseen word is not turned into <UNK>. It is split into known
        pieces: characters and merged pairs that training already stored.
        A character that never appeared in training becomes <UNK>.
        """
        ids = []
        for token in self.encode_tokens(text):
            if token in self.token_to_id:
                ids.append(self.token_to_id[token])
            else:
                # Only a never-seen character reaches this path.
                if self.UNK not in self.token_to_id:
                    self._add_token(self.UNK)
                ids.append(self.token_to_id[self.UNK])
        return ids

    def decode(self, ids):
        """Turn ids back into text by joining the stored pieces."""
        pieces = []
        for token_id in ids:
            pieces.append(self.id_to_token.get(token_id, self.UNK))
        return "".join(pieces)


def repo_root():
    """Return the repository root, one folder above src/."""
    return Path(__file__).resolve().parents[1]


def load_text(path):
    """Read a UTF-8 text file."""
    return Path(path).read_text(encoding="utf-8")


def run_demo():
    """Train BPE on the history file and encode a sentence and an unseen word."""
    history_path = repo_root() / "data" / "england_history.txt"
    text = load_text(history_path)

    tokenizer = BPETokenizer()
    merge_log = tokenizer.train(text, NUM_MERGES)

    print("BPE trained on:", history_path.name)
    print("merges:", NUM_MERGES)
    print()
    for item in merge_log:
        left, right = item["pair"]
        print(
            f"merge {item['step']}: pair ({left!r}, {right!r}) "
            f"-> new token {item['new_token']!r}  count={item['count']}"
        )

    known = "Harold became king"
    # "kingdom" is not a word in the history text, but its characters are.
    unseen = "kingdom"

    known_tokens = tokenizer.encode_tokens(known)
    known_ids = tokenizer.encode(known)
    unseen_tokens = tokenizer.encode_tokens(unseen)
    unseen_ids = tokenizer.encode(unseen)

    print()
    print("encode sentence:", known)
    print("tokens:", known_tokens)
    print("ids:", known_ids)
    print("decode:", tokenizer.decode(known_ids))
    print()
    print("encode unseen word:", unseen)
    print("tokens:", unseen_tokens)
    print("ids:", unseen_ids)
    print("decode:", tokenizer.decode(unseen_ids))
    print("Note: 'kingdom' was not in the text, so BPE split it into known pieces")
    print("instead of replacing the whole word with <UNK>.")


if __name__ == "__main__":
    run_demo()
