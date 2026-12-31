"""Guess whether Dickens, Austen, or Conan Doyle wrote a passage.

One small GPT is trained for each author. All three share one tokenizer,
the same amount of text, and the same training budget. The model that
finds a passage least surprising (lowest loss) names the author.

    python src/author_detector.py train
    python src/author_detector.py predict "Some passage ..."
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from attention_model import (
    BATCH_SIZE,
    CONTEXT_SIZE,
    EMBEDDING_SIZE,
    LEARNING_RATE,
    batch_loss,
    make_batch,
)
from author_corpus import AUTHORS, load_books, normalize
from bpe_tokenizer import repo_root
from fast_bpe_tokenizer import FastByteBPETokenizer
from gpt_model import NUM_BLOCKS, NUM_HEADS, GPTModel, build_gpt_model
from next_token_model import SEED


CHECKPOINT_DIR = repo_root() / "checkpoints" / "author_detector"
# Models trained on the wider mix of books from step 11.
DIVERSE_DIR = repo_root() / "checkpoints" / "author_detector_diverse"

CHARS_PER_BOOK = 400_000
NUM_MERGES = 512
TRAINING_STEPS = 2000

PASSAGE_TOKENS = 200
PASSAGES_PER_BOOK = 100
MIN_TOKENS = 20
# Half of the 32-token context. Fixed before any fresh book was scored
# with overlapping windows.
WINDOW_STEP = CONTEXT_SIZE // 2


# ---------- data ----------

def equal_slices(books, chars_per_book=CHARS_PER_BOOK):
    """Take the same number of characters from the start of every book."""
    return {author: [text[:chars_per_book] for _, text in items]
            for author, items in books.items()}


def train_shared_tokenizer(train_texts, num_merges=NUM_MERGES):
    """One tokenizer for all authors, learned from training text only."""
    tokenizer = FastByteBPETokenizer()
    joined = "\n".join(text for texts in train_texts.values() for text in texts)
    tokenizer.train(joined, num_merges)
    return tokenizer


def encode_equally(tokenizer, train_texts):
    """Encode the texts and keep the same number of tokens from every book."""
    encoded = {author: [tokenizer.encode(text) for text in texts]
               for author, texts in train_texts.items()}
    length = min(len(ids) for books in encoded.values() for ids in books)
    return {author: torch.tensor([i for ids in books for i in ids[:length]])
            for author, books in encoded.items()}


def sample_passages(ids, length=PASSAGE_TOKENS, count=PASSAGES_PER_BOOK):
    """Evenly spaced, non-overlapping passages from one book."""
    count = min(count, len(ids) // length)
    stride = len(ids) // count
    return [ids[i * stride:i * stride + length] for i in range(count)]


# ---------- training ----------

def train_author_model(vocab_size, ids, steps=TRAINING_STEPS, seed=SEED, **sizes):
    """Train one GPT. Every author gets the same start and the same budget."""
    if seed == SEED:
        model = build_gpt_model(vocab_size, **sizes)
    else:
        torch.manual_seed(seed)
        model = GPTModel(vocab_size, **sizes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        loss = batch_loss(model, *make_batch(ids, model.context_size, BATCH_SIZE, generator))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    return model


# ---------- scoring ----------

def overlap_stride(context_size):
    """How far the scoring window moves when windows overlap.

    Half the context, so a token that starts a new non-overlapping window
    is later scored with the text just before that window.
    """
    return max(1, context_size // 2)


def scoring_windows(length, size, stride):
    """Yield (start, input_end, first_new_target) for each scoring window.

    `input_end` is exclusive and matches the current non-overlapping cut:
    inputs are ids[start:input_end] and they predict ids[start+1:input_end+1].
    With a stride smaller than `size`, each later window scores only the
    tokens that the earlier windows have not already scored, so every token
    after the first is scored once.
    """
    if stride < 1 or stride > size:
        raise ValueError(f"The window step must be between 1 and {size}.")
    scored = 0
    start = 0
    while True:
        input_end = min(start + size, length - 1)
        first_new = max(start + 1, scored + 1)
        if first_new <= input_end:
            yield start, input_end, first_new
            scored = input_end
        if start + size >= length - 1:
            break
        start += stride
        if start >= length - 1:
            break


def context_for_target(length, size, stride, target):
    """Return (start, target) of the tokens the model sees when scoring `target`.

    `target` is an index in the passage. The model sees ids[start:target]
    and predicts ids[target].
    """
    for start, input_end, first_new in scoring_windows(length, size, stride):
        if first_new <= target <= input_end:
            return start, target
    raise ValueError(f"Token {target} is not scored in a passage of {length} tokens.")


def passage_losses(model, passages, stride=None):
    """Average loss per predicted token for each passage.

    All passages must have the same length. By default a passage is cut
    into non-overlapping windows of the model's context size, and every
    token after the first is scored. A smaller `stride` slides the window
    so a later token can see the text just before its old window. Each
    token is still scored once.
    """
    ids = torch.as_tensor(passages)
    count, length = ids.shape
    size = model.context_size
    if stride is None:
        stride = size
    total = torch.zeros(count)
    with torch.no_grad():
        for start, input_end, first_new in scoring_windows(length, size, stride):
            inputs = ids[:, start:input_end]
            targets = ids[:, start + 1:input_end + 1]
            scores = model(inputs)
            losses = F.cross_entropy(scores.transpose(1, 2), targets, reduction="none")
            total += losses[:, first_new - (start + 1):].sum(dim=1)
    return total / (length - 1)


def unigram_model(ids, vocab_size):
    """Baseline: only how often each token occurs, ignoring order."""
    counts = torch.bincount(ids, minlength=vocab_size).float() + 1.0
    return -torch.log(counts / counts.sum())


def unigram_losses(token_losses, passages):
    return token_losses[torch.as_tensor(passages)[:, 1:]].mean(dim=1)


def predict(losses):
    """Return the author with the lowest loss."""
    return min(losses, key=losses.get)


def confusion_matrix(true_authors, predicted, authors):
    """matrix[true][predicted] = number of passages."""
    matrix = {a: {b: 0 for b in authors} for a in authors}
    for actual, guess in zip(true_authors, predicted):
        matrix[actual][guess] += 1
    return matrix


def accuracy(true_authors, predicted):
    return sum(a == p for a, p in zip(true_authors, predicted)) / len(true_authors)


# ---------- saving and loading ----------

def save_tokenizer(tokenizer, path):
    merges = [[left.hex(), right.hex()] for left, right in tokenizer.merges]
    Path(path).write_text(json.dumps({"merges": merges}), encoding="utf-8")


def load_tokenizer(path):
    tokenizer = FastByteBPETokenizer()
    for left, right in json.loads(Path(path).read_text(encoding="utf-8"))["merges"]:
        pair = (bytes.fromhex(left), bytes.fromhex(right))
        tokenizer.merges.append(pair)
        tokenizer._add_token(pair[0] + pair[1])
    return tokenizer


def save_detector(folder, tokenizer, models, sizes):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # A correction fitted for older models no longer applies.
    (folder / "correction.json").unlink(missing_ok=True)
    save_tokenizer(tokenizer, folder / "tokenizer.json")
    for author, model in models.items():
        torch.save({"sizes": sizes, "weights": model.state_dict()}, folder / f"{author}.pt")


def load_detector(folder=CHECKPOINT_DIR):
    folder = Path(folder)
    if not (folder / "tokenizer.json").exists():
        raise FileNotFoundError(f"No trained detector in {folder}")
    tokenizer = load_tokenizer(folder / "tokenizer.json")
    models = {}
    for author in AUTHORS:
        checkpoint = torch.load(folder / f"{author}.pt", map_location="cpu", weights_only=True)
        model = GPTModel(len(tokenizer.token_to_id), **checkpoint["sizes"])
        model.load_state_dict(checkpoint["weights"])
        model.eval()
        models[author] = model
    return tokenizer, models


def save_correction(folder, correction):
    """Save {author: number added to its loss}. An empty dict means none."""
    (Path(folder) / "correction.json").write_text(json.dumps(correction), encoding="utf-8")


def load_correction(folder=CHECKPOINT_DIR):
    path = Path(folder) / "correction.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def score_text(tokenizer, models, text, stride=None):
    """Return ({author: loss}, number of tokens) for one passage.

    The default stride keeps the current non-overlapping windows.
    """
    ids = tokenizer.encode(normalize(text))
    if len(ids) < MIN_TOKENS:
        raise ValueError(f"The passage has {len(ids)} tokens. Please give at least {MIN_TOKENS}.")
    return {author: passage_losses(model, [ids], stride=stride)[0].item()
            for author, model in models.items()}, len(ids)


# ---------- commands ----------

def print_matrix(matrix):
    authors = list(matrix)
    print("  " + f"{'true \\ predicted':<18}" + "".join(f"{a:>10}" for a in authors))
    for actual in authors:
        print("  " + f"{actual:<18}" + "".join(f"{matrix[actual][a]:>10}" for a in authors))


def run_training(steps=TRAINING_STEPS, folder=CHECKPOINT_DIR):
    started = time.time()
    train_books = load_books("train")
    test_books = load_books("test")
    authors = list(AUTHORS)

    print("Books")
    for author in authors:
        print(f"  {AUTHORS[author]}")
        print("    train: " + "; ".join(title for title, _ in train_books[author]))
        print("    test:  " + "; ".join(title for title, _ in test_books[author]))

    train_texts = equal_slices(train_books)
    tokenizer = train_shared_tokenizer(train_texts)
    vocab_size = len(tokenizer.token_to_id)
    train_ids = encode_equally(tokenizer, train_texts)
    print()
    print(f"Shared tokenizer: {vocab_size} tokens, learned from training books only")
    print(f"Per author: {len(train_ids[authors[0]]):,} training tokens, {steps:,} steps")

    models = {}
    for author in authors:
        begin = time.time()
        models[author] = train_author_model(vocab_size, train_ids[author], steps)
        print(f"  trained {author} in {time.time() - begin:.0f} s", flush=True)

    sizes = {"context_size": CONTEXT_SIZE, "embedding_size": EMBEDDING_SIZE,
             "num_heads": NUM_HEADS, "num_blocks": NUM_BLOCKS}
    save_detector(folder, tokenizer, models, sizes)

    baselines = {a: unigram_model(train_ids[a], vocab_size) for a in authors}
    true_authors, gpt_guesses, base_guesses = [], [], []
    print()
    print(f"Results on held-out books ({PASSAGES_PER_BOOK} passages of "
          f"{PASSAGE_TOKENS} tokens per book)")
    print(f"  {'book':<32} {'author':<9} {'GPT':>6} {'baseline':>9}")
    for author in authors:
        for title, text in test_books[author]:
            passages = torch.tensor(sample_passages(tokenizer.encode(text)))
            gpt = torch.stack([passage_losses(models[a], passages) for a in authors], dim=1)
            base = torch.stack([unigram_losses(baselines[a], passages) for a in authors], dim=1)
            actual = [author] * len(passages)
            gpt_book = [authors[i] for i in gpt.argmin(dim=1).tolist()]
            base_book = [authors[i] for i in base.argmin(dim=1).tolist()]
            print(f"  {title:<32} {author:<9} {accuracy(actual, gpt_book):>6.0%} "
                  f"{accuracy(actual, base_book):>9.0%}")
            true_authors += actual
            gpt_guesses += gpt_book
            base_guesses += base_book

    print()
    print(f"Accuracy on {len(true_authors)} passages")
    print(f"  one GPT per author:        {accuracy(true_authors, gpt_guesses):.1%}")
    print(f"  token-frequency baseline:  {accuracy(true_authors, base_guesses):.1%}")
    print(f"  random guessing:           {1 / len(authors):.1%}")
    print()
    print("Confusion matrix: one GPT per author")
    print_matrix(confusion_matrix(true_authors, gpt_guesses, authors))
    print()
    print("Confusion matrix: token-frequency baseline")
    print_matrix(confusion_matrix(true_authors, base_guesses, authors))
    print()
    print(f"Saved tokenizer and models to {folder}")
    print(f"Total time: {time.time() - started:.0f} s")


def run_prediction(text, folder=CHECKPOINT_DIR, overlap=False):
    try:
        tokenizer, models = load_detector(folder)
    except FileNotFoundError as error:
        command = "author_diversity.py" if Path(folder) == DIVERSE_DIR else "author_detector.py train"
        sys.exit(f"{error}. Run this first: python src/{command}")
    stride = overlap_stride(next(iter(models.values())).context_size) if overlap else None
    try:
        losses, num_tokens = score_text(tokenizer, models, text, stride=stride)
    except ValueError as error:
        sys.exit(str(error))

    print(f"Passage length: {num_tokens} tokens")
    if overlap:
        print(f"Scoring: overlapping windows, step {stride}")
    else:
        print("Scoring: current non-overlapping windows")
    correction = load_correction(folder)
    if correction:
        corrected = {author: loss + correction[author] for author, loss in losses.items()}
        print("Loss per model (lower means a better fit):")
        print(f"  {'':<20} {'raw':>7} {'corrected':>10}")
        for author in sorted(corrected, key=corrected.get):
            print(f"  {AUTHORS[author]:<20} {losses[author]:>7.3f} {corrected[author]:>10.3f}")
        losses = corrected
    else:
        print("Loss per model (lower means a better fit):")
        for author, loss in sorted(losses.items(), key=lambda item: item[1]):
            print(f"  {AUTHORS[author]:<20} {loss:.3f}")
    print(f"Predicted author: {AUTHORS[predict(losses)]}")
    if num_tokens < PASSAGE_TOKENS:
        print(f"Note: accuracy was measured on {PASSAGE_TOKENS}-token passages. "
              "Shorter passages are less reliable.")
    print("The detector always picks one of these three authors.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Guess the author of an English passage.")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train, save, and evaluate the detector")
    train.add_argument("--steps", type=int, default=TRAINING_STEPS)

    guess = commands.add_parser("predict", help="predict the author of a passage")
    source = guess.add_mutually_exclusive_group(required=True)
    source.add_argument("passage", nargs="?", help="the passage text")
    source.add_argument("--file", type=Path, help="a text file containing the passage")
    guess.add_argument("--diverse", action="store_true",
                       help="use the models trained on more books in step 11")
    guess.add_argument("--overlap", action="store_true",
                       help="score with overlapping windows; the default keeps the current windows")

    args = parser.parse_args(argv)
    if args.command == "train":
        run_training(args.steps)
    else:
        text = args.file.read_text(encoding="utf-8") if args.file else args.passage
        run_prediction(text, DIVERSE_DIR if args.diverse else CHECKPOINT_DIR, overlap=args.overlap)


if __name__ == "__main__":
    main()
