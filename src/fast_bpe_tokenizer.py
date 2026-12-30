"""A faster version of the byte-level BPE tokenizer for long texts.

The tokenizer from step 4 scans the whole text again for every merge.
This version first cuts the text into short chunks, such as " king".
Each different chunk is processed once and weighted by how often it
occurs. Merges never cross from one chunk into the next.

Ids, decoding, and the merge rule come from ByteBPETokenizer.
"""

import re
from collections import Counter

from byte_bpe_tokenizer import ByteBPETokenizer


# A chunk is an optional space followed by non-space characters,
# or a run of whitespace on its own. Joining the chunks restores the text.
CHUNK_PATTERN = re.compile(r" ?\S+|\s+")


def split_into_chunks(text):
    """Cut text into short chunks without losing any character."""
    return CHUNK_PATTERN.findall(text)


class FastByteBPETokenizer(ByteBPETokenizer):
    """Byte-level BPE that counts repeated chunks only once."""

    def __init__(self):
        super().__init__()
        self._cache = {}

    def train(self, text, num_merges):
        """Learn merges from the chunks of the training text."""
        self.merges = []
        self.merge_log = []
        self._cache = {}

        chunk_counts = Counter(split_into_chunks(text))
        chunks = [[bytes([value]) for value in chunk.encode("utf-8")] for chunk in chunk_counts]
        weights = list(chunk_counts.values())

        # Count all pairs once, then only update the counts that change.
        pair_counts = Counter()
        chunks_with_pair = {}
        for index, tokens in enumerate(chunks):
            self._count(index, tokens, weights[index], pair_counts, chunks_with_pair)

        for step in range(1, num_merges + 1):
            if not pair_counts:
                break
            # Same rule as before: highest count wins, then the smaller pair.
            pair = min(pair_counts, key=lambda item: (-pair_counts[item], item))
            count = pair_counts[pair]
            new_token = pair[0] + pair[1]

            for index in list(chunks_with_pair[pair]):
                self._count(index, chunks[index], -weights[index], pair_counts, chunks_with_pair)
                chunks[index] = self._merge_pair(chunks[index], pair)
                self._count(index, chunks[index], weights[index], pair_counts, chunks_with_pair)

            self.merges.append(pair)
            self._add_token(new_token)
            self.merge_log.append(
                {"step": step, "pair": pair, "new_token": new_token, "count": count}
            )

        return self.merge_log

    def _count(self, index, tokens, weight, pair_counts, chunks_with_pair):
        """Add (or, with a negative weight, remove) one chunk's pairs."""
        for pair in zip(tokens, tokens[1:]):
            pair_counts[pair] += weight
            if weight > 0:
                chunks_with_pair.setdefault(pair, set()).add(index)
            else:
                chunks_with_pair[pair].discard(index)
                if pair_counts[pair] == 0:
                    del pair_counts[pair]

    def _encode_chunk(self, chunk):
        """Encode one chunk and remember the answer."""
        if chunk not in self._cache:
            tokens = [bytes([value]) for value in chunk.encode("utf-8")]
            for pair in self.merges:
                if len(tokens) == 1:
                    break
                if pair[0] in tokens:
                    tokens = self._merge_pair(tokens, pair)
            self._cache[chunk] = tokens
        return self._cache[chunk]

    def encode_tokens(self, text):
        """Encode every chunk and join the results."""
        tokens = []
        for chunk in split_into_chunks(text):
            tokens.extend(self._encode_chunk(chunk))
        return tokens
