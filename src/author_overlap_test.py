"""Compare the published author detector with overlapping scoring windows.

The models, the tokenizer, and the correction stay as they are. Only the
way a passage is cut into windows changes. The window step and the
success criterion below were fixed before any fresh book was scored with
overlapping windows. Each book counts as one observation. Nothing is
trained or saved.
"""

import sys

import torch

import author_detector as detector
import author_fresh_test as fresh
from author_corpus import AUTHORS, load_books


# Window step and success criterion, fixed in advance. The books are the
# same 20 fresh books as the latest detector evaluation in step 12.
WINDOW_STEP = detector.WINDOW_STEP
MIN_GAIN = 0.02
MAX_P = 0.05
# Token 32 is the first token of the second non-overlapping window.
# Token 33 is the first token that window has to predict.
DEMO_TARGET = detector.CONTEXT_SIZE + 1


def decode_ids(tokenizer, ids):
    return tokenizer.decode(list(ids))


def describe_context(tokenizer, ids, stride, target=DEMO_TARGET):
    """Show which tokens the model sees when it scores `target`."""
    size = detector.CONTEXT_SIZE
    start, end = detector.context_for_target(len(ids), size, stride, target)
    seen = ids[start:end]
    return {
        "stride": stride,
        "start": start,
        "count": len(seen),
        "text": decode_ids(tokenizer, seen),
        "target_text": decode_ids(tokenizer, [ids[target]]),
        "before_window": decode_ids(tokenizer, ids[max(0, size - WINDOW_STEP):size]),
    }


def print_context_demo(tokenizer, ids):
    current = describe_context(tokenizer, ids, detector.CONTEXT_SIZE)
    overlap = describe_context(tokenizer, ids, WINDOW_STEP)
    print("Context for one token")
    print("  Passage: the opening of Nicholas Nickleby, a held-out book.")
    print(f"  The published detector uses windows of {detector.CONTEXT_SIZE} tokens.")
    print(f"  Token {DEMO_TARGET} is the first token that the second window must predict.")
    print(f"  Target token: {current['target_text']!r}")
    print(f"  Text just before that window ({WINDOW_STEP} tokens): {current['before_window']!r}")
    print()
    print(f"  Current windows, step {current['stride']}:")
    print(f"    the model sees {current['count']} token(s): {current['text']!r}")
    print(f"  Overlapping windows, step {overlap['stride']}:")
    print(f"    the model sees {overlap['count']} token(s): {overlap['text']!r}")
    if current["before_window"] in overlap["text"] and current["before_window"] not in current["text"]:
        print("  Overlapping windows score this token with the text just before its window.")
    else:
        print("  The overlapping context does not include the text just before the window.")


def book_correct_counts(models, correction, books, stride):
    """Correct passages per book for one scoring stride."""
    configured = []
    for label, passages in books:
        losses = torch.stack(
            [detector.passage_losses(models[a], passages, stride=stride) for a in AUTHORS], dim=1)
        configured.append(int(((losses + correction).argmin(dim=1) == label).sum()))
    return configured


def print_summary(name, summary):
    print(f"  {name}: mean change per book {100 * summary['gain']:+.2f} points, "
          f"overlap better on {summary['wins']}, worse on {summary['losses']}, "
          f"tied on {summary['ties']}, p = {summary['p']:.3f}")


def is_success(summary):
    return summary["gain"] >= MIN_GAIN and summary["p"] < MAX_P


def main():
    try:
        tokenizer, models = detector.load_detector(detector.CHECKPOINT_DIR)
    except FileNotFoundError as error:
        sys.exit(f"{error}. Run this first: python src/author_detector.py train")
    if not (detector.CHECKPOINT_DIR / "correction.json").exists():
        sys.exit("No correction in checkpoints/author_detector. Run src/author_calibration.py first.")
    correction = torch.tensor(
        [detector.load_correction(detector.CHECKPOINT_DIR).get(a, 0.0) for a in AUTHORS])

    print(f"Window step, fixed in advance: {WINDOW_STEP} tokens "
          f"(half of the {detector.CONTEXT_SIZE}-token context).")
    print(f"Success criterion: overlapping windows must gain at least {100 * MIN_GAIN:.0f} points "
          f"per book on average, with p < {MAX_P}.")
    print("Otherwise keep the current non-overlapping windows.")
    print(f"Published detector: {fresh.describe(correction)}")
    print()

    # One passage from a held-out book, used only to show the context change.
    demo_text = load_books("fresh")["dickens"][0][1].split("\n\n")[0]
    demo_ids = tokenizer.encode(demo_text)[:detector.PASSAGE_TOKENS]
    print_context_demo(tokenizer, demo_ids)
    print()

    authors = list(AUTHORS)
    titles, owners, books = [], [], []
    for author, items in load_books("fresh").items():
        for title, text in items:
            titles.append(title)
            owners.append(author)
            books.append((authors.index(author), fresh.book_passages(tokenizer, text)))
    n = len(books[0][1])

    print(f"Scoring {len(books)} fresh books, {n} passages each...", flush=True)
    current = book_correct_counts(models, correction, books, stride=detector.CONTEXT_SIZE)
    overlap = book_correct_counts(models, correction, books, stride=WINDOW_STEP)

    def row(name, author, rows, digits=1):
        cells = "".join(
            f"{sum(column[i] for i in rows) / (n * len(rows)):>13.{digits}%}"
            for column in (current, overlap))
        print(f"  {name:<29}{author:<9}{cells}")

    print()
    print(f"  {'':<38}{'published detector':^26}")
    print(f"  {'':<38}" + "".join(f"{h:>13}" for h in ("current", "overlap")))
    for i, title in enumerate(titles):
        row(title, owners[i], [i])
    print()
    for author in dict.fromkeys(owners):
        row(f"all {author} books", "", [i for i, o in enumerate(owners) if o == author], digits=2)
    row("all books", "", range(len(books)), digits=2)

    result = fresh.summarize([b - a for a, b in zip(current, overlap)], n)
    print()
    print_summary("Book-level comparison (decides)", result)
    print()
    if is_success(result):
        print("Verdict: the criterion is met. Keep overlapping windows.")
    else:
        print("Verdict: the criterion is not met. Keep the current windows.")


if __name__ == "__main__":
    main()
