"""A next-token model with one hand-written causal self-attention head.

The model from step 5 always looks at exactly 4 previous tokens and
joins their vectors side by side. This model looks at up to 32 tokens
and learns how much weight to give each of them.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from bpe_tokenizer import load_text
from next_token_model import SEED, NextTokenModel, to_text
from overfitting_demo import BOOK_PATH, EVAL_EXAMPLES, prepare_data, train_model


CONTEXT_SIZE = 32
EMBEDDING_SIZE = 64

TRAINING_STEPS = 3000
REPORT_EVERY = 500
BATCH_SIZE = 32
LEARNING_RATE = 0.005

EXAMPLE_TEXT = "The King of England was"
SAMPLE_LENGTH = 80


class CausalSelfAttention(nn.Module):
    """One attention head. Each token may look only at itself and earlier tokens."""

    def __init__(self, embedding_size, context_size, head_size=None):
        super().__init__()
        # Step 8 uses several smaller heads. By default the size is unchanged.
        head_size = head_size or embedding_size
        self.query = nn.Linear(embedding_size, head_size, bias=False)
        self.key = nn.Linear(embedding_size, head_size, bias=False)
        self.value = nn.Linear(embedding_size, head_size, bias=False)
        # Row i, column j is True when token i is allowed to see token j.
        self.register_buffer("mask", causal_mask(context_size))

    def forward(self, x):
        length = x.shape[1]
        query = self.query(x)  # what this token is looking for
        key = self.key(x)      # what this token offers
        value = self.value(x)  # what this token passes on

        # How well every query matches every key.
        scores = query @ key.transpose(1, 2) / math.sqrt(key.shape[-1])
        # Hide future tokens. After softmax their weight is exactly 0.
        scores = scores.masked_fill(~self.mask[:length, :length], float("-inf"))
        weights = torch.softmax(scores, dim=-1)

        # Each output is a weighted mix of the visible values.
        return weights @ value, weights


def causal_mask(length):
    """Lower triangle of True values: position i sees positions 0..i."""
    return torch.tril(torch.ones(length, length, dtype=torch.bool))


class AttentionModel(nn.Module):
    """Token and position embeddings, one attention head, one output layer."""

    def __init__(self, vocab_size, context_size=CONTEXT_SIZE, embedding_size=EMBEDDING_SIZE):
        super().__init__()
        self.context_size = context_size
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        # Attention alone ignores order, so every position gets its own vector.
        self.position_embedding = nn.Embedding(context_size, embedding_size)
        self.attention = CausalSelfAttention(embedding_size, context_size)
        self.output = nn.Linear(embedding_size, vocab_size)

        # Small starting values make training steadier.
        nn.init.normal_(self.token_embedding.weight, std=0.1)
        nn.init.normal_(self.position_embedding.weight, std=0.1)

    def forward(self, inputs, return_weights=False):
        positions = torch.arange(inputs.shape[1])
        x = self.token_embedding(inputs) + self.position_embedding(positions)
        mixed, weights = self.attention(x)
        # Keep the token's own vector and add what attention collected.
        scores = self.output(x + mixed)
        return (scores, weights) if return_weights else scores


def build_attention_model(vocab_size, **sizes):
    torch.manual_seed(SEED)
    return AttentionModel(vocab_size, **sizes)


def make_batch(ids, context_size, batch_size, generator):
    """Pick random windows. Targets are the same windows shifted by one."""
    starts = torch.randint(len(ids) - context_size, (batch_size, 1), generator=generator)
    positions = starts + torch.arange(context_size)
    return ids[positions], ids[positions + 1]


def batch_loss(model, inputs, targets):
    scores = model(inputs)
    return F.cross_entropy(scores.reshape(-1, scores.shape[-1]), targets.reshape(-1))


def measure_loss(model, ids, batches=8):
    """Average loss over the same fixed set of windows every time."""
    generator = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        losses = [
            batch_loss(model, *make_batch(ids, model.context_size, BATCH_SIZE, generator)).item()
            for _ in range(batches)
        ]
    return sum(losses) / len(losses)


def train_attention(model, train_ids, val_ids, steps=TRAINING_STEPS,
                    report_every=REPORT_EVERY, batch_size=BATCH_SIZE,
                    learning_rate=LEARNING_RATE):
    """Train the model and record train and validation loss."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(SEED)
    history = []
    for step in range(steps + 1):
        if step % report_every == 0:
            history.append((step, measure_loss(model, train_ids), measure_loss(model, val_ids)))
        if step == steps:
            break
        loss = batch_loss(model, *make_batch(train_ids, model.context_size, batch_size, generator))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return history


def windows_before(ids, positions, context_size):
    """For each position, return the `context_size` tokens just before it."""
    offsets = torch.arange(-context_size, 0)
    return ids[positions[:, None] + offsets], ids[positions]


def train_matched_baseline(vocab_size, train_ids, steps=TRAINING_STEPS):
    """The step 5 model, given the same embedding size and training budget."""
    torch.manual_seed(SEED)
    model = NextTokenModel(vocab_size, embedding_size=EMBEDDING_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(SEED)
    # The attention model makes BATCH_SIZE * CONTEXT_SIZE predictions per step.
    predictions = BATCH_SIZE * CONTEXT_SIZE
    for _ in range(steps):
        positions = torch.randint(model.context_size, len(train_ids), (predictions,),
                                  generator=generator)
        loss = batch_loss(model, *windows_before(train_ids, positions, model.context_size))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def eval_positions(num_ids, count=EVAL_EXAMPLES, longest_context=CONTEXT_SIZE):
    """Evenly spaced target positions that leave room for the longest context."""
    return torch.linspace(longest_context, num_ids - 1, count).long()


def next_token_scores(model, inputs):
    """Scores for the token that follows each window, for either model type."""
    scores = model(inputs)
    return scores[:, -1] if scores.dim() == 3 else scores


def comparison_loss(model, ids, positions):
    """Loss on exactly the same target tokens for every model."""
    inputs, targets = windows_before(ids, positions, model.context_size)
    with torch.no_grad():
        return F.cross_entropy(next_token_scores(model, inputs), targets).item()


def generate(model, start_ids, length=SAMPLE_LENGTH, seed=SEED):
    """Predict one token at a time, using at most the last `context_size` tokens."""
    generator = torch.Generator().manual_seed(seed)
    ids = list(start_ids)
    with torch.no_grad():
        for _ in range(length):
            window = torch.tensor([ids[-model.context_size:]])
            probabilities = torch.softmax(next_token_scores(model, window)[0], dim=0)
            ids.append(torch.multinomial(probabilities, 1, generator=generator).item())
    return ids


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def print_attention(model, tokenizer, text):
    """Print the attention weights as a table. A dot marks a masked future token."""
    ids = tokenizer.encode(text)
    labels = [repr(to_text(tokenizer, [token_id])) for token_id in ids]
    with torch.no_grad():
        _, weights = model(torch.tensor([ids]), return_weights=True)
    weights = weights[0]

    width = max(len(label) for label in labels) + 1
    print(" " * width + "".join(f"{label:>{width}}" for label in labels) + "    sum")
    for row, label in enumerate(labels):
        cells = ""
        for column in range(len(ids)):
            cell = f"{weights[row, column].item():.2f}" if column <= row else "."
            cells += f"{cell:>{width}}"
        print(f"{label:<{width}}{cells}   {weights[row].sum().item():.2f}")
    future = weights[~causal_mask(len(ids))]
    print(f"largest weight on a future token: {future.max().item():.1f}")


def run_demo():
    tokenizer, train_text, val_text = prepare_data(load_text(BOOK_PATH))
    vocab_size = len(tokenizer.token_to_id)
    train_ids = torch.tensor(tokenizer.encode(train_text))
    val_ids = torch.tensor(tokenizer.encode(val_text))

    print("book: A Child's History of England by Charles Dickens")
    print(f"vocabulary size: {vocab_size}, context: {CONTEXT_SIZE} tokens, "
          f"embedding size: {EMBEDDING_SIZE}")

    model = build_attention_model(vocab_size)
    history = train_attention(model, train_ids, val_ids)

    print()
    print("Training")
    print("  step   train loss   validation loss")
    for step, train_loss, val_loss in history:
        print(f"  {step:4d}   {train_loss:10.3f}   {val_loss:15.3f}")

    print()
    print(f"Attention weights for {EXAMPLE_TEXT!r}")
    print("Each row is the token that looks. Each column is a token it looks at.")
    print("A dot is a masked future token.")
    print_attention(model, tokenizer, EXAMPLE_TEXT)

    original, _ = train_model(vocab_size, train_ids.tolist(), val_ids.tolist())
    matched = train_matched_baseline(vocab_size, train_ids)
    positions = eval_positions(len(val_ids))

    print()
    print(f"Comparison on the same {len(positions):,} validation tokens (lower is better)")
    print(f"  {'model':<42} context   parameters   validation loss")
    rows = [
        ("previous model, as in step 6", original),
        ("previous model, embedding 64, same budget", matched),
        ("one attention head", model),
    ]
    for name, candidate in rows:
        loss = comparison_loss(candidate, val_ids, positions)
        print(f"  {name:<42} {candidate.context_size:7d}   "
              f"{count_parameters(candidate):10,d}   {loss:15.3f}")
    print("  Same budget: same number of steps, predictions per step, and learning rate.")

    print()
    print(f"Generated sample (starts with {EXAMPLE_TEXT!r})")
    print(to_text(tokenizer, generate(model, tokenizer.encode(EXAMPLE_TEXT))))


if __name__ == "__main__":
    run_demo()
