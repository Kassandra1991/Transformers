"""Fit a per-model loss correction for the author detector.

One author's model may give a higher loss on any text, which makes the
detector pick that author too rarely. A correction is one number per
model, added to its loss before the lowest one is chosen.

The correction is fitted only on the calibration books. The test books
are used once, at the end, to compare before and after.
"""

import torch
from torch.nn import functional as F

import author_detector as detector
from author_corpus import AUTHORS, load_books


CALIBRATION_PASSAGES = 200
NUM_FOLDS = 5
# Keeps the corrections small, so they do not chase noise.
PENALTY = 0.1


def fit_correction(losses, labels, penalty=PENALTY):
    """Learn one number to add to each model's loss.

    `losses` has one row per passage and one column per model.
    `labels` holds the column of the true author.
    """
    # Only differences between models matter, so remove each row's mean.
    centered = losses - losses.mean(dim=1, keepdim=True)
    correction = torch.zeros(losses.shape[1], requires_grad=True)
    # How strongly a difference in loss counts. Shared by all models.
    log_scale = torch.tensor(2.0, requires_grad=True)
    optimizer = torch.optim.LBFGS([correction, log_scale], max_iter=200,
                                  line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        shift = correction - correction.mean()
        scores = -(centered + shift) * log_scale.exp()
        value = F.cross_entropy(scores, labels) + penalty * shift.pow(2).sum()
        value.backward()
        return value

    optimizer.step(objective)
    shift = correction.detach()
    return shift - shift.mean()


def accuracy(losses, labels):
    return (losses.argmin(dim=1) == labels).float().mean().item()


def fold_ids(groups, num_folds=NUM_FOLDS):
    """Give each passage a fold. Every fold is one contiguous part of each book."""
    folds = torch.zeros(len(groups), dtype=torch.long)
    for group in groups.unique():
        members = (groups == group).nonzero().flatten()
        folds[members] = torch.arange(len(members)) * num_folds // len(members)
    return folds


def cross_validated_accuracy(losses, labels, groups, num_folds=NUM_FOLDS):
    """Score each part of the calibration books with a correction fitted on the rest."""
    folds = fold_ids(groups, num_folds)
    corrected = torch.empty_like(losses)
    for fold in range(num_folds):
        held_out = folds == fold
        correction = fit_correction(losses[~held_out], labels[~held_out])
        corrected[held_out] = losses[held_out] + correction
    return accuracy(corrected, labels)


def choose_correction(losses, labels, groups):
    """Return (correction, kept, accuracy before, cross-validated accuracy).

    The correction is kept only if it helps on calibration data.
    """
    before = accuracy(losses, labels)
    after = cross_validated_accuracy(losses, labels, groups)
    if after > before:
        return fit_correction(losses, labels), True, before, after
    return torch.zeros(losses.shape[1]), False, before, after


def collect(tokenizer, models, split, count):
    """Losses of every model on passages from one split."""
    authors = list(AUTHORS)
    losses, labels, groups, titles = [], [], [], []
    for author, books in load_books(split).items():
        for title, text in books:
            passages = torch.tensor(detector.sample_passages(tokenizer.encode(text), count=count))
            losses.append(torch.stack(
                [detector.passage_losses(models[a], passages) for a in authors], dim=1))
            labels += [authors.index(author)] * len(passages)
            groups += [len(titles)] * len(passages)
            titles.append((title, author))
    return torch.cat(losses), torch.tensor(labels), torch.tensor(groups), titles


def matrix(losses, labels):
    authors = list(AUTHORS)
    return detector.confusion_matrix([authors[i] for i in labels.tolist()],
                                     [authors[i] for i in losses.argmin(dim=1).tolist()],
                                     authors)


def main(folder=detector.CHECKPOINT_DIR):
    tokenizer, models = detector.load_detector(folder)
    authors = list(AUTHORS)

    losses, labels, groups, titles = collect(tokenizer, models, "calibration",
                                             CALIBRATION_PASSAGES)
    print(f"Calibration books ({CALIBRATION_PASSAGES} passages of "
          f"{detector.PASSAGE_TOKENS} tokens each)")
    for title, author in titles:
        print(f"  {title:<24} {author}")

    print()
    print("Average loss (rows: true author, columns: model)")
    print("  " + " " * 10 + "".join(f"{a:>10}" for a in authors))
    for i, author in enumerate(authors):
        means = losses[labels == i].mean(dim=0).tolist()
        print("  " + f"{author:<10}" + "".join(f"{m:>10.3f}" for m in means))

    correction, kept, before, after = choose_correction(losses, labels, groups)
    print()
    print(f"Calibration accuracy before: {before:.1%}")
    print(f"Calibration accuracy after ({NUM_FOLDS}-fold cross-validation): {after:.1%}")
    if kept:
        print("The correction helps on calibration data, so it is kept.")
    else:
        print("The correction does not help on calibration data, so it is dropped.")
    print("Correction added to each loss:")
    for author, value in zip(authors, correction.tolist()):
        print(f"  {author:<10} {value:+.3f}")

    saved = dict(zip(authors, correction.tolist())) if kept else {}
    detector.save_correction(folder, saved)

    # The decision is final. Now look at the test books once.
    test_losses, test_labels, test_groups, test_titles = collect(
        tokenizer, models, "test", detector.PASSAGES_PER_BOOK)
    corrected = test_losses + correction

    print()
    print(f"Test books ({len(test_labels)} passages)")
    print(f"  {'book':<32} {'author':<9} {'before':>7} {'after':>7}")
    for g, (title, author) in enumerate(test_titles):
        rows = test_groups == g
        print(f"  {title:<32} {author:<9} {accuracy(test_losses[rows], test_labels[rows]):>7.0%} "
              f"{accuracy(corrected[rows], test_labels[rows]):>7.0%}")
    print(f"  {'all':<42} {accuracy(test_losses, test_labels):>7.1%} "
          f"{accuracy(corrected, test_labels):>7.1%}")
    print()
    print("Confusion matrix before")
    detector.print_matrix(matrix(test_losses, test_labels))
    print()
    print("Confusion matrix after")
    detector.print_matrix(matrix(corrected, test_labels))


if __name__ == "__main__":
    main()
