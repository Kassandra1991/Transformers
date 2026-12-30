"""Retrain the author detector on a wider mix of books and compare.

The tokenizer, the number of training tokens per author, the model, the
training budget, and the test passages all stay the same as in step 9.
Only the choice of training text changes. The new models are saved in a
separate folder, so the old ones are kept.
"""

import argparse
import math
import sys

import torch

import author_calibration as calibration
import author_detector as detector
from author_corpus import AUTHORS, load_books
from next_token_model import SEED


def allocate(lengths, total):
    """Share `total` tokens as evenly as possible over books of given lengths.

    A book that is too short for an equal share gives everything it has,
    and the other books split the rest.
    """
    if sum(lengths) < total:
        raise ValueError("Not enough text to reach the requested size")
    shares = [0] * len(lengths)
    remaining = total
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    for done, i in enumerate(order):
        shares[i] = min(lengths[i], remaining // (len(lengths) - done))
        remaining -= shares[i]
    return shares


def mixed_training_ids(tokenizer, books, total):
    """Build `total` training tokens per author from all of that author's books.

    Returns ({author: tokens}, {author: tokens taken from each book}).
    """
    mixed, used = {}, {}
    for author, items in books.items():
        encoded = [tokenizer.encode(text[:detector.CHARS_PER_BOOK]) for _, text in items]
        used[author] = allocate([len(ids) for ids in encoded], total)
        mixed[author] = torch.tensor(
            [t for ids, n in zip(encoded, used[author]) for t in ids[:n]])
    return mixed, used


def diverse_books():
    original, extra = load_books("train"), load_books("extra")
    return {author: original[author] + extra[author] for author in AUTHORS}


def train_all(vocab_size, train_ids, seed=SEED):
    models = {}
    for author, ids in train_ids.items():
        print(f"  training {author} (seed {seed})", flush=True)
        models[author] = detector.train_author_model(vocab_size, ids, seed=seed)
    return models


def mcnemar_p(before_right, after_right):
    """Two-sided exact McNemar test on paired right/wrong answers.

    It asks how surprising the difference would be if both detectors were
    equally good and every passage were independent.
    """
    gained = int((~before_right & after_right).sum())
    lost = int((before_right & ~after_right).sum())
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def evaluate(tokenizer, models):
    """Fit a correction on the calibration books, then score the test books."""
    losses, labels, groups, _ = calibration.collect(
        tokenizer, models, "calibration", calibration.CALIBRATION_PASSAGES)
    correction, kept, cal_before, cal_after = calibration.choose_correction(losses, labels, groups)
    test_losses, test_labels, test_groups, titles = calibration.collect(
        tokenizer, models, "test", detector.PASSAGES_PER_BOOK)
    return {
        "raw": test_losses,
        "calibrated": test_losses + correction,
        # For information only: the fitted correction even when it was dropped.
        "forced": test_losses + (correction if kept else calibration.fit_correction(losses, labels)),
        "labels": test_labels,
        "groups": test_groups,
        "titles": titles,
        "kept": kept,
        "calibration": (cal_before, cal_after),
        "correction": correction,
    }


def right(result, kind):
    return result[kind].argmin(dim=1) == result["labels"]


def mean(values):
    return values.float().mean().item()


def print_table(result, columns, headers, books=True):
    """Print accuracy overall, per author, and optionally per book."""
    labels = result["labels"]

    def row(name, rows):
        print(f"  {name:<30}" + "".join(f"{mean(c[rows]):>14.1%}" for c in columns))

    print(f"  {'':<30}" + "".join(f"{h:>14}" for h in headers))
    row("overall", torch.ones_like(labels, dtype=torch.bool))
    for i, author in enumerate(AUTHORS):
        row(author, labels == i)
    if books:
        print()
        for g, (title, _) in enumerate(result["titles"]):
            row(title, result["groups"] == g)


HEADERS = ("old raw", "new raw", "old calib.", "new calib.")


def four_columns(old, new):
    return [right(r, k) for k in ("raw", "calibrated") for r in (old, new)]


def print_comparison(old, new):
    labels = old["labels"]
    print()
    print(f"Accuracy on the same {len(labels)} test passages")
    print_table(old, four_columns(old, new), HEADERS)
    print("  'calib.' follows the rule of step 10: a dropped correction changes nothing.")

    print()
    print("Is the change larger than chance? (McNemar test over passages)")
    for kind in ("raw", "calibrated"):
        before, after = right(old, kind), right(new, kind)
        gained = int((~before & after).sum())
        lost = int((before & ~after).sum())
        print(f"  {kind:<11} gained {gained:>3}, lost {lost:>3}, p = {mcnemar_p(before, after):.3f}")
    print("  This test treats passages as independent. Passages from one book are related,")
    print("  so these p-values are too optimistic.")

    if not (old["kept"] and new["kept"]):
        print()
        print("For information only: the fitted correction applied even if it was dropped")
        print_table(old, [right(old, "forced"), right(new, "forced")],
                    ("old forced", "new forced"), books=False)

    for kind in ("raw", "calibrated"):
        if kind == "calibrated" and not new["kept"]:
            continue
        print()
        print(f"Confusion matrix: new models, {kind}")
        detector.print_matrix(calibration.matrix(new[kind], labels))


def print_calibration(name, result):
    before, after = result["calibration"]
    status = "kept" if result["kept"] else "dropped"
    values = ", ".join(f"{a} {v:+.3f}" for a, v in zip(AUTHORS, result["correction"].tolist()))
    detail = f" ({values})" if result["kept"] else ""
    print(f"  {name}: {before:.2%} -> {after:.2%}, {status}{detail}")


def print_seeds(runs):
    print("  " + f"{'':<30}" + "".join(f"{h:>14}" for h in HEADERS))
    total = [torch.zeros(len(runs[0][1]["labels"])) for _ in HEADERS]
    for seed, a, b in runs:
        columns = four_columns(a, b)
        total = [t + c.float() for t, c in zip(total, columns)]
        print(f"  {'seed ' + str(seed):<30}" + "".join(f"{mean(c):>14.1%}" for c in columns))
    print()
    print(f"Mean over {len(runs)} seeds")
    print_table(runs[0][1], [t / len(runs) for t in total], HEADERS, books=False)


def baseline_accuracy(train_ids, tokenizer, vocab_size):
    authors = list(AUTHORS)
    tables = [detector.unigram_model(train_ids[a], vocab_size) for a in authors]
    hits = total = 0
    for author, books in load_books("test").items():
        for _, text in books:
            passages = torch.tensor(detector.sample_passages(tokenizer.encode(text)))
            losses = torch.stack([detector.unigram_losses(t, passages) for t in tables], dim=1)
            hits += int((losses.argmin(dim=1) == authors.index(author)).sum())
            total += len(passages)
    return hits / total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--extra-seeds", type=int, default=0,
                        help="repeat both trainings with this many other seeds")
    parser.add_argument("--reuse", action="store_true",
                        help="score the saved new models again without retraining them")
    args = parser.parse_args(argv)

    try:
        tokenizer, old_models = detector.load_detector(detector.CHECKPOINT_DIR)
        if args.reuse:
            _, new_models = detector.load_detector(detector.DIVERSE_DIR)
    except FileNotFoundError as error:
        sys.exit(f"{error}. Run src/author_detector.py train first, "
                 "then src/author_diversity.py without --reuse.")
    vocab_size = len(tokenizer.token_to_id)
    old_ids = detector.encode_equally(tokenizer, detector.equal_slices(load_books("train")))
    total = len(old_ids["dickens"])

    books = diverse_books()
    new_ids, used = mixed_training_ids(tokenizer, books, total)
    print(f"Training tokens per author: {total:,} in both mixes")
    for author, items in books.items():
        print(f"  {AUTHORS[author]} ({len(items)} books, {len(new_ids[author]):,} tokens)")
        for (title, _), n in zip(items, used[author]):
            print(f"    {n:>8,}  {title}")

    if not args.reuse:
        print()
        new_models = train_all(vocab_size, new_ids)
        sizes = {"context_size": detector.CONTEXT_SIZE, "embedding_size": detector.EMBEDDING_SIZE,
                 "num_heads": detector.NUM_HEADS, "num_blocks": detector.NUM_BLOCKS}
        detector.save_detector(detector.DIVERSE_DIR, tokenizer, new_models, sizes)

    old, new = evaluate(tokenizer, old_models), evaluate(tokenizer, new_models)
    detector.save_correction(detector.DIVERSE_DIR,
                             dict(zip(AUTHORS, new["correction"].tolist())) if new["kept"] else {})

    print()
    print("Calibration (cross-validated on the calibration books)")
    print_calibration("old", old)
    print_calibration("new", new)
    print_comparison(old, new)

    print()
    print(f"Token-frequency baseline: old mix {baseline_accuracy(old_ids, tokenizer, vocab_size):.1%}, "
          f"new mix {baseline_accuracy(new_ids, tokenizer, vocab_size):.1%}")

    if args.extra_seeds:
        print()
        print("Repeating both trainings with other seeds")
        runs = [(SEED, old, new)]
        for seed in range(SEED + 1, SEED + 1 + args.extra_seeds):
            runs.append((seed,
                         evaluate(tokenizer, train_all(vocab_size, old_ids, seed)),
                         evaluate(tokenizer, train_all(vocab_size, new_ids, seed))))
        print()
        print("Overall accuracy per seed")
        print_seeds(runs)

    print()
    print(f"New models are in {detector.DIVERSE_DIR}")
    print(f"Old models are unchanged in {detector.CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
