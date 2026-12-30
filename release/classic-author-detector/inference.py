"""Guess whether Dickens, Austen, or Conan Doyle wrote an English passage.

    python inference.py "Some passage of about 100 words ..."
    python inference.py --file passage.txt
    python inference.py --no-calibration "Some passage ..."
"""

import argparse
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent


def normalize(text):
    """Give quotes, dashes, accents, and spacing the form used in training."""
    text = re.sub(r"[\"“”„‘’‚`´]", "'", text)
    text = re.sub(r"'{2,}", "'", text)
    text = re.sub(r"\s*(?:[—–―]|-{2,})\s*", "--", text)
    text = text.replace("…", "...")
    text = re.sub(r"\.(?: ?\.){2,}", "...", text)
    text = text.replace("æ", "ae").replace("œ", "oe").replace("Æ", "Ae").replace("Œ", "Oe")
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    text = re.sub(r"[_*\[\]{}|<>]", "", text)
    return " ".join(text.split())


class Tokenizer:
    """Byte-level BPE. Ids 0-255 are single bytes, later ids follow the merge order."""

    def __init__(self, merges):
        self.merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in merges]
        self.ids = {bytes([i]): i for i in range(256)}
        for left, right in self.merges:
            self.ids.setdefault(left + right, len(self.ids))
        self.cache = {}

    def encode_chunk(self, chunk):
        if chunk not in self.cache:
            tokens = [bytes([b]) for b in chunk.encode("utf-8")]
            for left, right in self.merges:
                if len(tokens) == 1:
                    break
                if left not in tokens:
                    continue
                merged, i = [], 0
                while i < len(tokens):
                    if tokens[i] == left and i + 1 < len(tokens) and tokens[i + 1] == right:
                        merged.append(left + right)
                        i += 2
                    else:
                        merged.append(tokens[i])
                        i += 1
                tokens = merged
            self.cache[chunk] = [self.ids[t] for t in tokens]
        return self.cache[chunk]

    def encode(self, text):
        return [i for chunk in re.findall(r" ?\S+|\s+", text) for i in self.encode_chunk(chunk)]


# Layer names match the keys in model.safetensors.

class Head(nn.Module):
    def __init__(self, size, head_size):
        super().__init__()
        self.query = nn.Linear(size, head_size, bias=False)
        self.key = nn.Linear(size, head_size, bias=False)
        self.value = nn.Linear(size, head_size, bias=False)

    def forward(self, x, mask):
        key = self.key(x)
        scores = self.query(x) @ key.transpose(1, 2) / math.sqrt(key.shape[-1])
        scores = scores.masked_fill(~mask, float("-inf"))
        return torch.softmax(scores, dim=-1) @ self.value(x)


class Attention(nn.Module):
    def __init__(self, size, num_heads):
        super().__init__()
        self.heads = nn.ModuleList(Head(size, size // num_heads) for _ in range(num_heads))
        self.projection = nn.Linear(size, size)

    def forward(self, x):
        mask = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool).tril()
        return self.projection(torch.cat([head(x, mask) for head in self.heads], dim=-1))


class FeedForward(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(size, 4 * size), nn.GELU(), nn.Linear(4 * size, size))

    def forward(self, x):
        return self.layers(x)


class Block(nn.Module):
    def __init__(self, size, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(size)
        self.attention = Attention(size, num_heads)
        self.norm2 = nn.LayerNorm(size)
        self.feed_forward = FeedForward(size)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size, context_size, embedding_size, num_heads, num_blocks):
        super().__init__()
        self.context_size = context_size
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        self.position_embedding = nn.Embedding(context_size, embedding_size)
        self.blocks = nn.Sequential(*[Block(embedding_size, num_heads) for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(embedding_size)
        self.output = nn.Linear(embedding_size, vocab_size)

    def forward(self, inputs):
        x = self.token_embedding(inputs) + self.position_embedding(torch.arange(inputs.shape[1]))
        return self.output(self.final_norm(self.blocks(x)))


@torch.no_grad()
def passage_loss(model, ids):
    """Average next-token loss over windows of the model's context size."""
    ids = torch.tensor([ids])
    length, size = ids.shape[1], model.context_size
    total = torch.zeros(1)
    for start in range(0, length - 1, size):
        inputs = ids[:, start:min(start + size, length - 1)]
        targets = ids[:, start + 1:start + 1 + inputs.shape[1]]
        losses = F.cross_entropy(model(inputs).transpose(1, 2), targets, reduction="none")
        total += losses.sum(dim=1)
    return (total / (length - 1))[0].item()


class AuthorDetector:
    def __init__(self, folder=HERE):
        folder = Path(folder)

        def read(name):
            return json.loads((folder / name).read_text(encoding="utf-8"))

        self.config = read("config.json")
        self.authors = self.config["authors"]
        self.offsets = read("calibration.json")["loss_offsets"]
        self.tokenizer = Tokenizer(read("tokenizer.json")["merges"])
        weights = load_file(folder / "model.safetensors")
        self.models = {}
        for author in self.authors:
            model = GPT(**self.config["architecture"])
            prefix = author + "."
            model.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
            self.models[author] = model.eval()

    def predict(self, text, calibrate=True):
        """Return the predicted author and every model's loss (lower is better)."""
        ids = self.tokenizer.encode(normalize(text))
        minimum = self.config["min_tokens"]
        if len(ids) < minimum:
            raise ValueError(f"The passage has {len(ids)} tokens. Please give at least {minimum}.")
        raw = {a: passage_loss(model, ids) for a, model in self.models.items()}
        losses = {a: v + self.offsets[a] for a, v in raw.items()} if calibrate else dict(raw)
        author = min(losses, key=losses.get)
        return {"author": author, "name": self.authors[author], "num_tokens": len(ids),
                "losses": losses, "raw_losses": raw, "calibrated": calibrate}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Guess the author of an English passage.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("passage", nargs="?", help="the passage text")
    source.add_argument("--file", type=Path, help="a UTF-8 text file containing the passage")
    parser.add_argument("--no-calibration", action="store_true", help="compare raw losses")
    args = parser.parse_args(argv)

    detector = AuthorDetector()
    text = args.file.read_text(encoding="utf-8") if args.file else args.passage
    try:
        result = detector.predict(text, calibrate=not args.no_calibration)
    except ValueError as error:
        sys.exit(str(error))

    print(f"Passage length: {result['num_tokens']} tokens")
    print("Loss per model (lower means a better fit):")
    for author, loss in sorted(result["losses"].items(), key=lambda item: item[1]):
        note = f"  (raw {result['raw_losses'][author]:.3f})" if result["calibrated"] else ""
        print(f"  {detector.authors[author]:<20} {loss:.3f}{note}")
    print(f"Predicted author: {result['name']}")
    if result["num_tokens"] < detector.config["evaluated_tokens"]:
        print(f"Note: accuracy was measured on {detector.config['evaluated_tokens']}-token "
              "passages. Shorter passages are less reliable.")
    print("The detector always picks one of these three authors.")


if __name__ == "__main__":
    main()
