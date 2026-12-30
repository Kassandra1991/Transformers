"""Train the next-token model on a whole book and watch for overfitting.

The book is cut into two contiguous parts. The model learns from the
first part (train). The second part (validation) is kept aside to check
how well the model predicts text it has never learned from.

The same experiment runs twice: once on a tiny slice of the train part
and once on the whole train part.
"""

import torch

from bpe_tokenizer import load_text, repo_root
from fast_bpe_tokenizer import FastByteBPETokenizer
from next_token_model import SEED, build_model, compute_loss, make_examples, measure_loss


BOOK_PATH = repo_root() / "data" / "childs_history_of_england.txt"

TRAIN_FRACTION = 0.9
NUM_MERGES = 256

# A few paragraphs: less than 0.5% of the train part.
TINY_SLICE_CHARS = 4000

TRAINING_STEPS = 800
REPORT_EVERY = 100
BATCH_SIZE = 256
LEARNING_RATE = 0.005

# Measuring the loss on a fixed sample keeps the demo fast.
EVAL_EXAMPLES = 5000


def split_text(text, train_fraction=TRAIN_FRACTION):
    """Cut the text once: the beginning is train, the end is validation."""
    cut = int(len(text) * train_fraction)
    # Move the cut to the next paragraph break so no word is split.
    paragraph_break = text.find("\n\n", cut)
    if paragraph_break != -1:
        cut = paragraph_break
    return text[:cut], text[cut:]


def tiny_slice(train_text, size=TINY_SLICE_CHARS):
    """Take a short piece from the start of the first chapter.

    This skips the title page and the table of contents.
    """
    start = max(train_text.find("\nCHAPTER I\n"), 0)
    return train_text[start:start + size]


def train_tokenizer(train_text, num_merges=NUM_MERGES):
    """Learn merges from the train part only."""
    tokenizer = FastByteBPETokenizer()
    tokenizer.train(train_text, num_merges)
    return tokenizer


def fixed_sample(inputs, targets, size=EVAL_EXAMPLES):
    """Pick evenly spaced examples, so every measurement uses the same ones."""
    if len(targets) <= size:
        return inputs, targets
    chosen = torch.linspace(0, len(targets) - 1, size).long()
    return inputs[chosen], targets[chosen]


def prepare_data(text, num_merges=NUM_MERGES):
    """Split the text first, then train the tokenizer on the train part only."""
    train_text, val_text = split_text(text)
    tokenizer = train_tokenizer(train_text, num_merges)
    return tokenizer, train_text, val_text


def run_experiment(vocab_size, train_ids, val_ids, steps=TRAINING_STEPS,
                   report_every=REPORT_EVERY, batch_size=BATCH_SIZE,
                   learning_rate=LEARNING_RATE):
    """Train a fresh model and record train and validation loss."""
    _, history = train_model(vocab_size, train_ids, val_ids, steps,
                             report_every, batch_size, learning_rate)
    return history


def train_model(vocab_size, train_ids, val_ids, steps=TRAINING_STEPS,
                report_every=REPORT_EVERY, batch_size=BATCH_SIZE,
                learning_rate=LEARNING_RATE):
    """Same as run_experiment, but also return the trained model."""
    train_inputs, train_targets = make_examples(train_ids)
    val_inputs, val_targets = fixed_sample(*make_examples(val_ids))
    check_inputs, check_targets = fixed_sample(train_inputs, train_targets)

    model = build_model(vocab_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(SEED)

    history = []
    for step in range(steps + 1):
        if step % report_every == 0:
            history.append((
                step,
                measure_loss(model, check_inputs, check_targets),
                measure_loss(model, val_inputs, val_targets),
            ))
        if step == steps:
            break

        # Learn from a small random batch of train examples.
        batch = torch.randint(len(train_targets), (batch_size,), generator=generator)
        loss = compute_loss(model, train_inputs[batch], train_targets[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model, history


def print_history(title, num_tokens, history):
    print()
    print(f"{title} ({num_tokens:,} train tokens)")
    print("  step   train loss   validation loss      gap")
    for step, train_loss, val_loss in history:
        print(f"  {step:4d}   {train_loss:10.3f}   {val_loss:15.3f}   {val_loss - train_loss:6.3f}")
    best_step, _, best_val = min(history, key=lambda row: row[2])
    print(f"  lowest validation loss: {best_val:.3f} at step {best_step}")
    print("  " + describe(history))


def describe(history):
    """Say in words what happened between the first and the last step."""
    _, train_start, val_start = history[0]
    _, train_end, val_end = history[-1]
    if train_end < train_start and val_end > val_start:
        return "overfitting: train loss fell, but validation loss ended higher than it started."
    if train_end < train_start and val_end < val_start:
        return "learning: both train loss and validation loss fell."
    return "no clear improvement."


def run_demo():
    text = load_text(BOOK_PATH)
    tokenizer, train_text, val_text = prepare_data(text)
    vocab_size = len(tokenizer.token_to_id)
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)
    tiny_ids = tokenizer.encode(tiny_slice(train_text))

    print("book: A Child's History of England by Charles Dickens")
    print(f"characters: {len(text):,}")
    print(f"train part: {len(train_text):,} characters, {len(train_ids):,} tokens")
    print(f"validation part: {len(val_text):,} characters, {len(val_ids):,} tokens")
    print(f"vocabulary size: {vocab_size} (256 bytes + {NUM_MERGES} merges, learned from train only)")

    tiny_history = run_experiment(vocab_size, tiny_ids, val_ids)
    print_history("Run 1: tiny slice of the train part", len(tiny_ids), tiny_history)

    full_history = run_experiment(vocab_size, train_ids, val_ids)
    print_history("Run 2: whole train part", len(train_ids), full_history)


if __name__ == "__main__":
    run_demo()
