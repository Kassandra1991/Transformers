"""Compare the old and the diverse author detector on fresh books.

The books in data/authors/fresh were never used in an earlier step. The
books and the success criterion below were fixed before any model scored
them. Each book counts as one observation. Nothing is trained or saved.
"""

import sys
from collections import Counter
from pathlib import Path

import torch

import author_calibration as calibration
import author_detector as detector
from author_corpus import AUTHORS, FRESH_EXCERPTS, load_books


PASSAGES_PER_EXCERPT = detector.PASSAGES_PER_BOOK // FRESH_EXCERPTS

# Success criterion, fixed in advance. It applies only to the comparison of
# the two detectors as they are configured for `predict`.
MIN_GAIN = 0.02
MAX_P = 0.05


def book_passages(tokenizer, text):
    """The same number of passages from every excerpt of one book."""
    passages = []
    for excerpt in text.strip().split("\n\n"):
        passages += detector.sample_passages(tokenizer.encode(excerpt), count=PASSAGES_PER_EXCERPT)
    return torch.tensor(passages)


def configured_correction(folder, tokenizer, models):
    """The correction `predict` uses, as a tensor in the order of AUTHORS.

    If the calibration step was never run for these models, the same rule
    is applied here in memory.
    """
    if (Path(folder) / "correction.json").exists():
        saved = detector.load_correction(folder)
        return torch.tensor([saved.get(a, 0.0) for a in AUTHORS])
    losses, labels, groups, _ = calibration.collect(
        tokenizer, models, "calibration", calibration.CALIBRATION_PASSAGES)
    return calibration.choose_correction(losses, labels, groups)[0]


def sign_flip_p(differences):
    """Two-sided exact permutation test on paired differences, one per book.

    If the two detectors were equally good, each book's difference could
    just as well have the opposite sign. The p-value is the share of all
    possible sign patterns whose total is at least as far from zero.
    """
    totals = Counter({0: 1})
    for d in differences:
        following = Counter()
        for total, ways in totals.items():
            following[total + d] += ways
            following[total - d] += ways
        totals = following
    observed = abs(sum(differences))
    extreme = sum(ways for total, ways in totals.items() if abs(total) >= observed)
    return extreme / 2 ** len(differences)


def summarize(differences, passages):
    """Book-level summary. `differences` are whole numbers of passages."""
    return {
        "gain": sum(differences) / (len(differences) * passages),
        "wins": sum(d > 0 for d in differences),
        "losses": sum(d < 0 for d in differences),
        "ties": sum(d == 0 for d in differences),
        "p": sign_flip_p(differences),
    }


def is_success(summary):
    return summary["gain"] >= MIN_GAIN and summary["p"] < MAX_P


def correct_counts(tokenizer, models, correction, books):
    """Correct passages per book: (raw, configured)."""
    raw, configured = [], []
    for label, passages in books:
        losses = torch.stack([detector.passage_losses(models[a], passages) for a in AUTHORS], dim=1)
        raw.append(int((losses.argmin(dim=1) == label).sum()))
        configured.append(int(((losses + correction).argmin(dim=1) == label).sum()))
    return raw, configured


def describe(correction):
    if not correction.any():
        return "no correction"
    return ", ".join(f"{a} {v:+.3f}" for a, v in zip(AUTHORS, correction.tolist()))


def print_summary(name, summary):
    print(f"  {name}: mean change per book {100 * summary['gain']:+.1f} points, "
          f"diverse better on {summary['wins']}, worse on {summary['losses']}, "
          f"tied on {summary['ties']}, p = {summary['p']:.3f}")


def main():
    loaded = []
    for folder, command in ((detector.CHECKPOINT_DIR, "author_detector.py train"),
                            (detector.DIVERSE_DIR, "author_diversity.py")):
        try:
            loaded.append(detector.load_detector(folder))
        except FileNotFoundError as error:
            sys.exit(f"{error}. Run this first: python src/{command}")
    (tokenizer, old_models), (other, new_models) = loaded
    if tokenizer.merges != other.merges:
        sys.exit("The two detectors use different tokenizers. Rerun src/author_diversity.py.")

    old_fix = configured_correction(detector.CHECKPOINT_DIR, tokenizer, old_models)
    new_fix = configured_correction(detector.DIVERSE_DIR, tokenizer, new_models)

    authors = list(AUTHORS)
    titles, owners, books = [], [], []
    for author, items in load_books("fresh").items():
        for title, text in items:
            titles.append(title)
            owners.append(author)
            books.append((authors.index(author), book_passages(tokenizer, text)))
    n = len(books[0][1])

    print(f"Success criterion: the diverse detector must gain at least {100 * MIN_GAIN:.0f} points "
          f"per book on average, with p < {MAX_P}.")
    print(f"Old detector:     {describe(old_fix)}")
    print(f"Diverse detector: {describe(new_fix)}")
    print(f"Scoring {len(books)} fresh books, {n} passages each...", flush=True)

    old_raw, old_set = correct_counts(tokenizer, old_models, old_fix, books)
    new_raw, new_set = correct_counts(tokenizer, new_models, new_fix, books)
    columns = [old_set, new_set, old_raw, new_raw]

    def row(name, author, rows):
        cells = "".join(f"{sum(c[i] for i in rows) / (n * len(rows)):>13.1%}" for c in columns)
        print(f"  {name:<29}{author:<9}{cells}")

    print()
    print(f"  {'':<38}{'as configured':^26}{'without calibration':^26}")
    print(f"  {'':<38}" + "".join(f"{h:>13}" for h in ("old", "diverse") * 2))
    for i, title in enumerate(titles):
        row(title, owners[i], [i])
    print()
    for author in dict.fromkeys(owners):
        row(f"all {author} books", "", [i for i, o in enumerate(owners) if o == author])
    row("all books", "", range(len(books)))

    main_result = summarize([b - a for a, b in zip(old_set, new_set)], n)
    raw_result = summarize([b - a for a, b in zip(old_raw, new_raw)], n)
    print()
    print_summary("As configured (decides)", main_result)
    print_summary("Without calibration    ", raw_result)
    print()
    if is_success(main_result):
        print("Verdict: the criterion is met. Keep the diverse detector.")
    else:
        print("Verdict: the criterion is not met. Keep the old detector.")


if __name__ == "__main__":
    main()
