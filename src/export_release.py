"""Export the author detector from steps 9 and 10 for Hugging Face.

Writes the weights, config, tokenizer, and calibration next to the model
card and inference code in release/classic-author-detector, then checks
that the exported detector gives the same answers. Nothing is uploaded.
"""

import importlib.util
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

import author_detector as detector
from author_corpus import AUTHORS, load_books
from bpe_tokenizer import repo_root


RELEASE_DIR = repo_root() / "release" / "classic-author-detector"
GENERATED = ("model.safetensors", "config.json", "tokenizer.json", "calibration.json")
TOLERANCE = 1e-5


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def export(source=detector.CHECKPOINT_DIR, target=RELEASE_DIR):
    source, target = Path(source), Path(target)
    tokenizer, models = detector.load_detector(source)
    if not (source / "correction.json").exists():
        raise FileNotFoundError(f"No correction in {source}. Run src/author_calibration.py first.")
    correction = detector.load_correction(source)
    sizes = torch.load(source / "dickens.pt", map_location="cpu", weights_only=True)["sizes"]

    # The causal masks are fixed, so only learned parameters are stored.
    weights = {f"{author}.{name}": value.detach().contiguous()
               for author, model in models.items() for name, value in model.named_parameters()}
    target.mkdir(parents=True, exist_ok=True)
    save_file(weights, target / "model.safetensors", metadata={"format": "pt"})
    write_json(target / "config.json", {
        "authors": AUTHORS,
        "architecture": {"vocab_size": len(tokenizer.token_to_id), **sizes},
        "min_tokens": detector.MIN_TOKENS,
        "evaluated_tokens": detector.PASSAGE_TOKENS,
    })
    detector.save_tokenizer(tokenizer, target / "tokenizer.json")
    write_json(target / "calibration.json", {
        "description": "Added to each model's loss before the lowest one is chosen.",
        "loss_offsets": {author: correction.get(author, 0.0) for author in AUTHORS},
    })


def load_inference(folder=RELEASE_DIR):
    spec = importlib.util.spec_from_file_location("release_inference", Path(folder) / "inference.py")
    module = importlib.util.module_from_spec(spec)
    # Keep __pycache__ out of the release folder.
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def verify(source, target, texts):
    """Compare both detectors on `texts`. Returns the largest loss difference."""
    tokenizer, models = detector.load_detector(source)
    correction = detector.load_correction(source)
    released = load_inference(target).AuthorDetector(target)
    largest = 0.0
    for text in texts:
        raw, count = detector.score_text(tokenizer, models, text)
        corrected = {a: v + correction.get(a, 0.0) for a, v in raw.items()}
        for calibrate, expected in ((True, corrected), (False, raw)):
            result = released.predict(text, calibrate=calibrate)
            largest = max(largest, *(abs(result["losses"][a] - expected[a]) for a in AUTHORS))
            if (result["author"] != detector.predict(expected) or result["num_tokens"] != count
                    or largest > TOLERANCE):
                raise AssertionError(f"The exported detector disagrees on: {text[:60]!r}")
    return largest


def sample_texts(per_book=5, chars=600):
    texts = []
    for split in ("test", "fresh"):
        for books in load_books(split).values():
            for _, text in books:
                stride = len(text) // per_book
                texts += [text[i * stride:i * stride + chars] for i in range(per_book)]
    return texts


def main():
    try:
        export()
    except FileNotFoundError as error:
        sys.exit(f"{error} (training: python src/author_detector.py train)")
    texts = sample_texts()
    largest = verify(detector.CHECKPOINT_DIR, RELEASE_DIR, texts)
    print(f"Exported to {RELEASE_DIR}")
    print(f"Same predictions on {len(texts)} passages, with and without calibration "
          f"(largest loss difference {largest:.1e}).")


if __name__ == "__main__":
    main()
