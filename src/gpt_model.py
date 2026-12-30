"""A small GPT-style transformer.

Step 7 had one attention head. This model runs several heads side by
side, adds a feed-forward network, and stacks a few such blocks.
It reuses the book, tokenizer, split, and training loop from step 7.
"""

import torch
from torch import nn

from attention_model import (
    BATCH_SIZE,
    CONTEXT_SIZE,
    EMBEDDING_SIZE,
    EXAMPLE_TEXT,
    TRAINING_STEPS,
    CausalSelfAttention,
    build_attention_model,
    comparison_loss,
    count_parameters,
    eval_positions,
    generate,
    train_attention,
    train_matched_baseline,
)
from bpe_tokenizer import load_text
from next_token_model import SEED, to_text
from overfitting_demo import BOOK_PATH, prepare_data, train_model


NUM_HEADS = 4
NUM_BLOCKS = 3


class MultiHeadAttention(nn.Module):
    """Several smaller attention heads working side by side."""

    def __init__(self, embedding_size, context_size, num_heads):
        super().__init__()
        if embedding_size % num_heads != 0:
            raise ValueError("embedding_size must be divisible by num_heads")
        head_size = embedding_size // num_heads
        # Each head is the one from step 7. It reads the whole vector
        # and returns only `head_size` numbers.
        self.heads = nn.ModuleList(
            CausalSelfAttention(embedding_size, context_size, head_size)
            for _ in range(num_heads)
        )
        # Mixes the outputs of all heads.
        self.projection = nn.Linear(embedding_size, embedding_size)

    def forward(self, x):
        outputs = [head(x)[0] for head in self.heads]
        return self.projection(torch.cat(outputs, dim=-1))


class FeedForward(nn.Module):
    """A small network applied to each token separately."""

    def __init__(self, embedding_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embedding_size, 4 * embedding_size),
            nn.GELU(),
            nn.Linear(4 * embedding_size, embedding_size),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    """Tokens share information, then each token processes what it got."""

    def __init__(self, embedding_size, context_size, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_size)
        self.attention = MultiHeadAttention(embedding_size, context_size, num_heads)
        self.norm2 = nn.LayerNorm(embedding_size)
        self.feed_forward = FeedForward(embedding_size)

    def forward(self, x):
        # `x + ...` is a residual connection: each part only adds a correction.
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class GPTModel(nn.Module):
    """Embeddings, a stack of transformer blocks, and an output layer."""

    def __init__(self, vocab_size, context_size=CONTEXT_SIZE,
                 embedding_size=EMBEDDING_SIZE, num_heads=NUM_HEADS,
                 num_blocks=NUM_BLOCKS):
        super().__init__()
        self.context_size = context_size
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        self.position_embedding = nn.Embedding(context_size, embedding_size)
        self.blocks = nn.Sequential(*[
            TransformerBlock(embedding_size, context_size, num_heads)
            for _ in range(num_blocks)
        ])
        self.final_norm = nn.LayerNorm(embedding_size)
        self.output = nn.Linear(embedding_size, vocab_size)

        # Same small starting values as in step 7.
        nn.init.normal_(self.token_embedding.weight, std=0.1)
        nn.init.normal_(self.position_embedding.weight, std=0.1)

    def forward(self, inputs):
        positions = torch.arange(inputs.shape[1])
        x = self.token_embedding(inputs) + self.position_embedding(positions)
        x = self.blocks(x)
        return self.output(self.final_norm(x))


def build_gpt_model(vocab_size, **sizes):
    torch.manual_seed(SEED)
    return GPTModel(vocab_size, **sizes)


def run_demo():
    tokenizer, train_text, val_text = prepare_data(load_text(BOOK_PATH))
    vocab_size = len(tokenizer.token_to_id)
    train_ids = torch.tensor(tokenizer.encode(train_text))
    val_ids = torch.tensor(tokenizer.encode(val_text))

    model = build_gpt_model(vocab_size)
    print("book: A Child's History of England by Charles Dickens")
    print(f"vocabulary size: {vocab_size}, context: {CONTEXT_SIZE} tokens, "
          f"embedding size: {EMBEDDING_SIZE}")
    print(f"model: {NUM_BLOCKS} blocks, {NUM_HEADS} heads each, "
          f"{count_parameters(model):,} parameters")

    history = train_attention(model, train_ids, val_ids)
    print()
    print("Training")
    print("  step   train loss   validation loss")
    for step, train_loss, val_loss in history:
        print(f"  {step:4d}   {train_loss:10.3f}   {val_loss:15.3f}")

    original, _ = train_model(vocab_size, train_ids.tolist(), val_ids.tolist())
    matched = train_matched_baseline(vocab_size, train_ids)
    one_head = build_attention_model(vocab_size)
    train_attention(one_head, train_ids, val_ids)

    positions = eval_positions(len(val_ids))
    print()
    print(f"Comparison on the same {len(positions):,} validation tokens (lower is better)")
    print(f"  {'model':<42} context   parameters   validation loss")
    rows = [
        ("fixed-window model, as in step 6", original),
        ("fixed-window model, embedding 64", matched),
        ("one attention head, as in step 7", one_head),
        ("small GPT", model),
    ]
    for name, candidate in rows:
        loss = comparison_loss(candidate, val_ids, positions)
        print(f"  {name:<42} {candidate.context_size:7d}   "
              f"{count_parameters(candidate):10,d}   {loss:15.3f}")
    print(f"  The last three rows use {TRAINING_STEPS:,} steps of "
          f"{BATCH_SIZE * CONTEXT_SIZE:,} predictions and the same learning rate.")

    print()
    print(f"Generated sample (starts with {EXAMPLE_TEXT!r})")
    print(to_text(tokenizer, generate(model, tokenizer.encode(EXAMPLE_TEXT))))


if __name__ == "__main__":
    run_demo()
