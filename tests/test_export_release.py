"""Tests for the Hugging Face release folder."""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RELEASE = ROOT / "release" / "classic-author-detector"

try:
    import torch
    import safetensors  # noqa: F401
except ImportError:
    torch = None

if torch is not None:
    import author_detector as detector
    import export_release
    from author_corpus import AUTHORS, normalize


class ReleaseFilesTests(unittest.TestCase):
    def test_model_card_covers_the_main_topics(self):
        card = (RELEASE / "README.md").read_text(encoding="utf-8")
        self.assertTrue(card.startswith("---\n"))
        for heading in ("Intended use", "How to use", "Data", "Architecture and training",
                        "Evaluation", "Fresh test set", "Calibration caveat", "Limitations", "License"):
            self.assertIn(heading, card)

    def test_license_and_cross_links(self):
        card = (RELEASE / "README.md").read_text(encoding="utf-8")
        self.assertIn("license: mit\n", card)
        self.assertIn("MIT License", (RELEASE / "LICENSE").read_text(encoding="utf-8"))
        self.assertIn("https://github.com/Kassandra1991/Transformers", card)
        self.assertIn("https://huggingface.co/KassandraToon/classic-author-detector", (ROOT / "README.md").read_text(encoding="utf-8"))

    def test_inference_imports_nothing_from_this_repo(self):
        code = (RELEASE / "inference.py").read_text(encoding="utf-8")
        for module in (ROOT / "src").glob("*.py"):
            self.assertNotIn(f"import {module.stem}", code)
            self.assertNotIn(f"from {module.stem} ", code)


@unittest.skipIf(torch is None, "PyTorch or safetensors is not installed. Use .venv/bin/python.")
class ExportTests(unittest.TestCase):
    TEXT = "“It’s late,” she said — the café was closed… and the rain kept falling on the old town. " * 3

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source, self.target = Path(folder.name) / "source", Path(folder.name) / "target"
        self.target.mkdir()
        shutil.copy(RELEASE / "inference.py", self.target)
        sizes = {"context_size": 8, "embedding_size": 8, "num_heads": 2, "num_blocks": 1}
        self.tokenizer = detector.train_shared_tokenizer({"x": [normalize(self.TEXT)]}, num_merges=20)
        models = {}
        for seed, author in enumerate(AUTHORS):
            torch.manual_seed(seed)
            models[author] = detector.GPTModel(len(self.tokenizer.token_to_id), **sizes).eval()
        detector.save_detector(self.source, self.tokenizer, models, sizes)

    def test_export_matches_the_original(self):
        detector.save_correction(self.source, {"dickens": -0.1, "austen": 0.0, "doyle": 0.1})
        export_release.export(self.source, self.target)
        for name in export_release.GENERATED:
            self.assertTrue((self.target / name).exists(), name)
        self.assertLessEqual(export_release.verify(self.source, self.target, [self.TEXT]), 1e-5)
        self.assertFalse((self.target / "__pycache__").exists())

        released = export_release.load_inference(self.target).AuthorDetector(self.target)
        self.assertEqual(released.tokenizer.encode(normalize(self.TEXT) + " €"),
                         self.tokenizer.encode(normalize(self.TEXT) + " €"))
        with self.assertRaises(ValueError):
            released.predict("Hello")

    def test_verify_notices_a_difference(self):
        detector.save_correction(self.source, {})
        export_release.export(self.source, self.target)
        path = self.target / "calibration.json"
        data = json.loads(path.read_text())
        data["loss_offsets"]["austen"] = 0.5
        path.write_text(json.dumps(data))
        with self.assertRaises(AssertionError):
            export_release.verify(self.source, self.target, [self.TEXT])

    def test_export_needs_the_calibration_step(self):
        with self.assertRaises(FileNotFoundError):
            export_release.export(self.source, self.target)


if __name__ == "__main__":
    unittest.main()
