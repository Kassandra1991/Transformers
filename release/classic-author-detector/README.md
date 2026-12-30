---
license: mit
language:
- en
library_name: pytorch
pipeline_tag: text-classification
tags:
- authorship-attribution
- stylometry
- safetensors
- educational
---

# Classic Author Detector

A small educational model that guesses whether an English passage was written by **Charles Dickens**, **Jane Austen**, or **Arthur Conan Doyle**.

It contains three tiny GPT-style language models, one trained on each author. The model that finds the passage least surprising (the lowest next-token loss) names the author. About four passages in five are attributed correctly when the passage really comes from one of these three authors.

The training code, the cleaned texts, and the step-by-step experiments behind this model are in the [Transformers repository on GitHub](https://github.com/Kassandra1991/Transformers).

## Intended use

- Learning how tokenization, small transformers, and authorship attribution by language-model loss work.
- Classroom demonstrations and experiments with 19th-century English fiction.

**Out of scope:** real authorship disputes, plagiarism checks, forensic or legal use, identifying living people, and any text that may have been written by someone else. The detector has no "none of these" answer.

## How to use

This is custom PyTorch code. It does not load through `transformers`. Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), download the files, and run from inside the folder:

```bash
hf download KassandraToon/classic-author-detector --local-dir classic-author-detector
cd classic-author-detector
pip install -r requirements.txt
python inference.py "It is a truth universally acknowledged, that a single man in possession of a good fortune must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters. 'My dear Mr. Bennet,' said his lady to him one day, 'have you heard that Netherfield Park is let at last?' Mr. Bennet replied that he had not. 'But it is,' returned she; 'for Mrs. Long has just been here, and she told me all about it.'"
python inference.py --file passage.txt
python inference.py --no-calibration --file passage.txt
```

From Python, with the folder on the import path:

```python
from inference import AuthorDetector

detector = AuthorDetector()
result = detector.predict(open("passage.txt", encoding="utf-8").read())
print(result["name"], result["losses"])
```

Give it about 100 words or more (200 tokens). Inputs shorter than 20 tokens are rejected. It runs on a CPU.

| File | Contents |
| --- | --- |
| `model.safetensors` | Weights of the three models, with keys prefixed `dickens.`, `austen.`, and `doyle.` |
| `config.json` | Author names, architecture, and passage lengths |
| `tokenizer.json` | The 512 learned BPE merges as hex-encoded byte pairs |
| `calibration.json` | The number added to each model's loss |
| `inference.py` | Normalization, tokenizer, model, and command-line interface |
| `requirements.txt` | PyTorch, safetensors, and NumPy |
| `LICENSE` | MIT license |

## Data

All texts are public-domain fiction obtained from Project Gutenberg. Each book belongs to exactly one split.

| Author | Training | Calibration | Original test |
| --- | --- | --- | --- |
| Charles Dickens | [Great Expectations](https://www.gutenberg.org/ebooks/1400), [Oliver Twist](https://www.gutenberg.org/ebooks/730), [David Copperfield](https://www.gutenberg.org/ebooks/766) | [Bleak House](https://www.gutenberg.org/ebooks/1023) | [A Tale of Two Cities](https://www.gutenberg.org/ebooks/98), [Hard Times](https://www.gutenberg.org/ebooks/786) |
| Jane Austen | [Emma](https://www.gutenberg.org/ebooks/158), [Sense and Sensibility](https://www.gutenberg.org/ebooks/161), [Mansfield Park](https://www.gutenberg.org/ebooks/141) | [Northanger Abbey](https://www.gutenberg.org/ebooks/121) | [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342), [Persuasion](https://www.gutenberg.org/ebooks/105) |
| Arthur Conan Doyle | [The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661), [The Memoirs of Sherlock Holmes](https://www.gutenberg.org/ebooks/834), [The White Company](https://www.gutenberg.org/ebooks/903) | [The Sign of the Four](https://www.gutenberg.org/ebooks/2097) | [The Hound of the Baskervilles](https://www.gutenberg.org/ebooks/2852), [The Lost World](https://www.gutenberg.org/ebooks/139) |

Training uses the opening part of each book, cut to the same length: 451,365 tokens per author. Front matter, licence text, chapter headings, and captions were removed. Quote marks, dashes, accents, and spacing are normalized in the same way for training and inference.

## Architecture and training

- **Tokenizer:** one shared byte-level BPE tokenizer with 768 tokens, learned from the training text only.
- **Model:** a decoder-only transformer per author with 3 pre-norm blocks, 4 attention heads, embedding size 64, a GELU feed-forward layer of width 256, learned position embeddings, and a context of 32 tokens. Each model has 250,624 parameters (751,872 in total), stored as float32.
- **Training:** next-token prediction from scratch, 2,000 AdamW steps, batches of 32 windows, learning rate 0.005, seed 42. All three models start from the same weights. Trained on a laptop CPU in about a minute.
- **Scoring:** a passage is cut into consecutive 32-token windows, and the loss is averaged over every token after the first.
- **Calibration:** a fixed offset per model (Dickens −0.027, Austen −0.021, Doyle +0.047) is added to the loss. The offsets were fitted on 200 passages from each calibration book and kept because 5-fold cross-validation within those books improved accuracy from 81.5% to 82.2%.

## Evaluation

Every test book contributes 100 passages of 200 tokens. Random guessing scores 33.3%. "Calibrated" is the default behaviour of `inference.py`.

| Test set | Raw | Calibrated |
| --- | --- | --- |
| Original: 6 books, 3 authors | 81.3% | 82.8% |
| Fresh: 20 books, Dickens and Doyle only | 79.5% | 78.85% |

### Original test set

| | Raw | Calibrated |
| --- | --- | --- |
| Dickens | 59.0% | 71.0% |
| Austen | 96.0% | 97.0% |
| Doyle | 89.0% | 80.5% |
| A Tale of Two Cities | 46% | 62% |
| Hard Times | 72% | 80% |
| Pride and Prejudice | 98% | 98% |
| Persuasion | 94% | 96% |
| The Hound of the Baskervilles | 95% | 89% |
| The Lost World | 83% | 72% |

A baseline that only counts token frequencies reaches 73.7% on the same passages, so most of the accuracy comes from simple word choice. These six books were looked at in several experiments, which makes this estimate less independent.

### Fresh test set

Twenty books that had played no part in training, calibration, or earlier experiments were chosen in advance. Sherlock Holmes stories and other works sharing characters with earlier books were avoided. Austen is absent because all her finished novels were already used, but the detector could still answer "Austen".

| | Raw | Calibrated |
| --- | --- | --- |
| Dickens (10 books) | 74.4% | 83.1% |
| Doyle (10 books) | 84.6% | 74.6% |

| True author \ Predicted (calibrated) | Dickens | Austen | Doyle |
| --- | --- | --- | --- |
| Dickens | 831 | 85 | 84 |
| Doyle | 179 | 75 | 746 |

<details>
<summary>Accuracy per book</summary>

| Book | Raw | Calibrated |
| --- | --- | --- |
| [Nicholas Nickleby](https://www.gutenberg.org/ebooks/967) | 68% | 75% |
| [The Old Curiosity Shop](https://www.gutenberg.org/ebooks/700) | 73% | 83% |
| [Barnaby Rudge](https://www.gutenberg.org/ebooks/917) | 66% | 81% |
| [Martin Chuzzlewit](https://www.gutenberg.org/ebooks/968) | 72% | 76% |
| [The Mystery of Edwin Drood](https://www.gutenberg.org/ebooks/564) | 70% | 85% |
| [A Christmas Carol](https://www.gutenberg.org/ebooks/46) | 79% | 88% |
| [The Chimes](https://www.gutenberg.org/ebooks/653) | 89% | 95% |
| [The Cricket on the Hearth](https://www.gutenberg.org/ebooks/678) | 76% | 82% |
| [The Battle of Life](https://www.gutenberg.org/ebooks/676) | 77% | 84% |
| [The Haunted Man](https://www.gutenberg.org/ebooks/644) | 74% | 82% |
| [Micah Clarke](https://www.gutenberg.org/ebooks/9504) | 93% | 88% |
| [The Refugees](https://www.gutenberg.org/ebooks/11413) | 94% | 88% |
| [Uncle Bernac](https://www.gutenberg.org/ebooks/10581) | 89% | 83% |
| [The Mystery of Cloomber](https://www.gutenberg.org/ebooks/7964) | 80% | 66% |
| [The Doings of Raffles Haw](https://www.gutenberg.org/ebooks/8394) | 85% | 73% |
| [Beyond the City](https://www.gutenberg.org/ebooks/356) | 70% | 59% |
| [The Parasite](https://www.gutenberg.org/ebooks/355) | 85% | 71% |
| [The Great Shadow](https://www.gutenberg.org/ebooks/11656) | 87% | 79% |
| [Round the Red Lamp](https://www.gutenberg.org/ebooks/423) | 88% | 79% |
| [The Captain of the Polestar](https://www.gutenberg.org/ebooks/294) | 75% | 60% |

</details>

The fresh test was designed to compare this detector with an alternative trained on the same amount of text from more books. The alternative scored 82.5%, 3.65 points higher, but the difference was not statistically significant at book level (p = 0.12), so under the rule fixed beforehand this detector was kept.

### Calibration caveat

**There is no reliable evidence that calibration improves overall accuracy.** It gained 1.5 points on the original six books and lost 0.65 points on the twenty fresh books. What it consistently does is move answers from Doyle towards Dickens. It was fitted on a single book per author, and the only Doyle calibration book is a Sherlock Holmes story. Use `--no-calibration` (or `calibrate=False`) to compare raw losses.

## Limitations

- **Closed set.** Every input is assigned to one of the three authors, including modern text, other languages, and nonsense.
- **Few books.** Three training books per author and 26 test books in total. Accuracy on single books ranges from 46% to 98%.
- **Topic and period are mixed with style.** The authors wrote decades apart about different subjects. Two thirds of Doyle's training text is Sherlock Holmes. Habits of particular editions, such as spelling, may remain.
- **Short context.** The models see at most 32 tokens, roughly 15 words, at a time.
- **Short inputs** are less reliable than the 200-token passages evaluated here.
- **No probabilities.** The output is a set of losses. A narrow gap between them means an uncertain guess.
- **One training run.** Across five seeds the same recipe averaged 80.5% raw and 81.5% calibrated on the original test set.
- **Historical content.** The source books reflect 19th- and early 20th-century attitudes, including prejudice and stereotypes.
- **Not a text generator.** The models are far too small to write coherent prose.

## License

The weights and code in this repository are released under the [MIT license](LICENSE).

Background on that choice:

- **Weights and code.** The models were trained from scratch and the code was written for this project.
- **Source texts.** Dickens (died 1870), Austen (1817), and Conan Doyle (1930) published these works long ago. They are in the public domain in the United States and in countries with a term of life plus 70 years. Copyright terms differ elsewhere.
- **Project Gutenberg.** Its license mainly governs redistribution of its ebooks with the Project Gutenberg name attached. Apart from the short example quotation above, this repository contains no book texts, and the Project Gutenberg headers were removed before training. The name is used here only to credit the source. See the [Project Gutenberg license](https://www.gutenberg.org/policy/license.html).
- **Dependencies.** PyTorch and safetensors are installed separately under their own licenses.

This section is general information and not legal advice.
