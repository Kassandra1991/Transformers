"""A tiny next-token prediction model in PyTorch.

The byte-level BPE tokenizer turns text into ids. The model looks at a few
ids and predicts the id that comes next. It has only two learned layers:
an embedding table and a linear output layer. It runs on the CPU.
"""

import torch
from torch import nn

from bpe_tokenizer import load_text, repo_root
from byte_bpe_tokenizer import NUM_BYTE_MERGES, ByteBPETokenizer


# A fixed seed makes the random starting weights and samples repeatable.
SEED = 42

# How many previous tokens the model sees.
CONTEXT_SIZE = 4

# How many numbers describe one token. Small enough to print in full.
EMBEDDING_SIZE = 8

TRAINING_STEPS = 300
LEARNING_RATE = 0.05
SAMPLE_LENGTH = 50


def make_examples(ids, context_size=CONTEXT_SIZE):
    """Build (input, target) examples from one list of ids.

    Each input is a window of `context_size` ids. Its target is the id
    right after that window, so the targets are shifted one step ahead.
    """
    ids = torch.tensor(ids, dtype=torch.long)
    inputs = ids[:-1].unfold(0, context_size, 1)
    targets = ids[context_size:]
    return inputs, targets


class NextTokenModel(nn.Module):
    """Embedding table followed by one linear layer."""

    def __init__(self, vocab_size, context_size=CONTEXT_SIZE, embedding_size=EMBEDDING_SIZE):
        super().__init__()
        self.context_size = context_size
        # One row of numbers per token. The rows start random.
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        # Turns the joined embeddings into one score for every token.
        self.output = nn.Linear(context_size * embedding_size, vocab_size)

    def forward(self, inputs):
        # (examples, context_size) -> (examples, context_size, embedding_size)
        vectors = self.embedding(inputs)
        # Put the vectors of each window side by side in one long vector.
        joined = vectors.flatten(start_dim=1)
        # (examples, vocab_size): a higher score means a more likely next token.
        return self.output(joined)


def compute_loss(model, inputs, targets):
    """Cross-entropy loss: lower means the model trusts the right token more."""
    return nn.functional.cross_entropy(model(inputs), targets)


def measure_loss(model, inputs, targets):
    """Return the current loss as a plain number."""
    with torch.no_grad():
        return compute_loss(model, inputs, targets).item()


def train(model, inputs, targets, steps=TRAINING_STEPS, learning_rate=LEARNING_RATE):
    """Adjust the embeddings and the linear layer to lower the loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for _ in range(steps):
        loss = compute_loss(model, inputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def generate(model, start_ids, length=SAMPLE_LENGTH, seed=SEED):
    """Predict one token at a time and append it to the text."""
    generator = torch.Generator().manual_seed(seed)
    ids = list(start_ids)
    with torch.no_grad():
        for _ in range(length):
            window = torch.tensor([ids[-model.context_size:]])
            probabilities = torch.softmax(model(window)[0], dim=0)
            next_id = torch.multinomial(probabilities, 1, generator=generator).item()
            ids.append(next_id)
    return ids


def build_tokenizer_and_ids():
    """Train the existing byte-level BPE tokenizer and encode the text."""
    text = load_text(repo_root() / "data" / "england_history.txt")
    tokenizer = ByteBPETokenizer()
    tokenizer.train(text, NUM_BYTE_MERGES)
    return tokenizer, tokenizer.encode(text)


def build_model(vocab_size):
    """Create a model with the same starting weights every time."""
    torch.manual_seed(SEED)
    return NextTokenModel(vocab_size)


def to_text(tokenizer, ids):
    """Decode ids for display.

    An untrained model can pick bytes that are not valid UTF-8. Those
    bytes are shown as a replacement character.
    """
    raw = b"".join(tokenizer.id_to_token[token_id] for token_id in ids)
    return raw.decode("utf-8", errors="replace")


def format_vector(model, token_id):
    """Return one embedding as a short, readable list."""
    return [round(value, 2) for value in model.embedding.weight[token_id].tolist()]


def run_demo():
    """Show examples, then compare the model before and after training."""
    # One CPU thread keeps the numbers repeatable.
    torch.set_num_threads(1)

    tokenizer, ids = build_tokenizer_and_ids()
    vocab_size = len(tokenizer.token_to_id)
    inputs, targets = make_examples(ids)
    model = build_model(vocab_size)

    print("training text: england_history.txt")
    print("vocabulary size:", vocab_size)
    print("tokens in text:", len(ids))
    print("training examples:", len(targets))
    print()
    print("input -> target")
    for window, target in zip(inputs[:5].tolist(), targets[:5].tolist()):
        pieces = [to_text(tokenizer, [token_id]) for token_id in window]
        print(f"  {window} -> {target}    {pieces} -> {to_text(tokenizer, [target])!r}")

    watched = "in"
    watched_id = tokenizer.token_to_id[watched.encode("utf-8")]
    start_ids = ids[:CONTEXT_SIZE]

    def show(label):
        print()
        print(label)
        print(f"  embedding of {watched!r} (id {watched_id}): {format_vector(model, watched_id)}")
        print(f"  loss: {measure_loss(model, inputs, targets):.3f}")
        print(f"  sample: {to_text(tokenizer, generate(model, start_ids))!r}")

    show("before training")
    train(model, inputs, targets)
    show(f"after training ({TRAINING_STEPS} steps)")
    print()
    print("Note: the model mostly memorized this tiny text.")


if __name__ == "__main__":
    run_demo()
