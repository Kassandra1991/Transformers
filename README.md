# Transformers

This project teaches tokenization step by step in Python. It has three tiny hand-written tokenizers: a word tokenizer, a character-level BPE tokenizer, and a byte-level BPE tokenizer. None of them uses an outside tokenizer library. Then the byte-level tokenizer feeds a tiny next-token prediction model in PyTorch. The same model is then trained on a whole book to show what overfitting looks like. After that comes one hand-written self-attention head, then a small GPT-style transformer. Then three such transformers guess the author of a passage, a small correction to their scores is tried, they are retrained on a wider mix of books, both versions are compared on fresh books, the kept detector is published on [Hugging Face](https://huggingface.co/KassandraToon/classic-author-detector), and overlapping scoring windows are tried on that published detector.

## Current design decisions

- Words are the simplest split. The tokenizer cuts text on whitespace, so each word is one token.
- The vocabulary is built from the training text. Only words that appear in that text get ids.
- A larger text lowers unseen words. More training text means more known words, so fewer later words become unknown.
- An unseen word is still `<UNK>` in the word tokenizer. A bigger vocabulary does not create an id for a word that never appeared.
- BPE starts from characters and learns frequent pairs. The training run uses a small fixed number of merges, 12, so the demo stays readable.
- An unseen word in BPE is split into known pieces. It does not become one `<UNK>` token when its characters were seen in training.
- Bytes cover every text, while characters from the training text do not. Byte-level BPE starts from the 256 bytes, so an unseen character becomes bytes and can be decoded back. Character-level BPE turns that same unseen character into `<UNK>`.
- The next-token model is only an embedding table and one linear layer. It looks at the last 4 tokens and predicts the next one. This is enough to show how token ids become learned numbers before we add attention.
- In step 5 the model reuses the byte-level BPE tokenizer with the same 8 merges and trains on the CPU with a fixed seed, so the demo runs in seconds and gives the same output each time on the same machine.
- The tiny training text in step 5 is only for learning. The model mostly memorizes it.
- In step 6 a whole book is cut into a train part and a validation part before any training. The tokenizer and the model learn only from the train part, and the validation part shows whether the model is overfitting.
- In step 7 one hand-written causal self-attention head looks at up to 32 tokens. A causal mask hides future tokens, and positional embeddings tell the model the order of tokens. It is compared with the previous model on the same validation tokens.
- In step 8 a small GPT-style transformer stacks 3 blocks, each with 4 attention heads, a feed-forward network, residual connections, and layer normalization. It keeps the data and training budget of step 7 so the comparison stays fair.
- In step 9 one small GPT is trained for each of three authors with a shared tokenizer and equal data and budget. The model with the lowest loss on a passage names the author, and testing uses whole books held out from training.
- In step 10 a per-model loss correction is fitted on one extra book per author. It is kept only if it helps on those books, and the test books are used once to measure it.
- In step 11 the same amount of training text is spread over more books per author. The test books stay the same, and the new models are saved apart from the old ones.
- In step 12 the two detectors are compared on 20 fresh books with a success criterion fixed in advance. Each book counts as one observation.
- In step 13 the detector from steps 9 and 10 is packaged in a self-contained folder for Hugging Face. The generated weights stay out of Git.
- In step 14 the published detector is scored again with overlapping windows. The models are not retrained. The current non-overlapping score stays the default.

## Step 1: words from one sentence

A tokenizer turns text into numbers that a model can use.

This version:

1. Splits a sentence on whitespace, so each word is one token.
2. Builds a vocabulary: a list of known words and the id of each word.
3. Encodes text: each word becomes its id.
4. Decodes ids: each id becomes a word again.

Id `0` is reserved for the special token `<UNK>`. The first new word gets id `1`, the next new word gets id `2`, and so on.

Example:

- `"The cat sat"` becomes the ids `[1, 2, 3]`
- `"The dog sat"` becomes the ids `[1, 0, 3]`

### Why unseen words become `<UNK>`

The vocabulary is built only from the words we showed it. In the first demo those words are `The`, `cat`, and `sat`.

The word `dog` was never added, so the tokenizer has no id for it. It writes `<UNK>` instead. After that, the original word is gone. Decode can only write `<UNK>`. It cannot bring `dog` back, because that word was never stored.

This is a real limit of a closed word vocabulary. Later steps can reduce the problem with other kinds of tokens, such as parts of words.

### Why we start with words

Word tokens are easy to see. You can look at a sentence, split it by spaces, and check each id by hand. That makes encode, decode, and `<UNK>` easy to understand before we move on to smaller pieces of text.

## Step 2: a larger history text

The file `data/england_history.txt` is a short original note about the Norman Conquest of England in 1066. The facts are public history. The wording was written for this lesson.

The second demo builds the vocabulary from that file, then encodes two sentences:

- one sentence made only of words from the text
- one sentence that contains a word absent from the text

The vocabulary is built from this training text. A larger text fills the vocabulary with more words, so fewer later words are unseen. Words such as `Harold`, `king`, and `England` now have ids, and a sentence built from those words can be encoded and decoded.

The remaining limit is the same as in step 1. A word that never appeared in the file is still `<UNK>`. A bigger vocabulary covers more of the language we showed it. It still cannot name a word it has never seen.

This tokenizer also splits only on whitespace. A word with a period, such as `England.`, is a different token from `England`.

## How to run the demo

From the repository root:

```bash
python3 src/word_tokenizer.py
```

The demo first builds a vocabulary from `"The cat sat"`, encodes `"The cat sat"` and `"The dog sat"`, and prints both results. Then it builds a vocabulary from `data/england_history.txt`, prints the vocabulary size, and encodes one known sentence and one sentence with an absent word.

## How to run the tests

From the repository root:

```bash
python3 -m unittest tests/test_word_tokenizer.py
```

The tests check encode, decode, an unknown word, a word from the history file, and a made-up word.

## Step 3: BPE learns frequent pairs

BPE, or byte pair encoding, starts from characters. It counts every adjacent pair, such as `a` next to `n`. It then merges the most frequent pair into one new token. After that merge it counts pairs again and repeats. This lesson stops after 12 merges, a small fixed number chosen so each step still fits on the screen.

The BPE demo trains on `data/england_history.txt` and prints every merge: the pair, the new token, and the count.

### Why an unseen word can be split

The word tokenizer stores whole words. If `kingdom` never appeared, that tokenizer can only write `<UNK>`.

BPE stores characters and the merged pieces. The word `kingdom` is not in the history text, but the letters `k`, `i`, `n`, `g`, `d`, `o`, and `m` are. BPE can therefore split `kingdom` into known pieces and later join those pieces back into `kingdom`.

A character that never appeared in training is still unknown. The useful change is that a new word made of known characters no longer has to disappear.

Decode joins the pieces in order. Because spaces are characters too, the joined pieces restore the original text.

## How to run the BPE demo

From the repository root:

```bash
python3 src/bpe_tokenizer.py
```

The word tokenizer demo is unchanged:

```bash
python3 src/word_tokenizer.py
```

## How to run the BPE tests

From the repository root:

```bash
python3 -m unittest tests/test_bpe_tokenizer.py
```

The BPE tests check a merge, encode, decode, and an unseen word split into pieces. The earlier word tokenizer tests still run with:

```bash
python3 -m unittest tests/test_word_tokenizer.py
```

## Step 4: an unseen character, then bytes

Character-level BPE can split an unseen word only when every character of that word appeared in training. The sentence `Harold became king €` contains a euro sign. `england_history.txt` has no `€`, so character BPE replaces that character with `<UNK>` and decode cannot restore the sentence.

Byte-level BPE starts from a different base vocabulary: the 256 possible bytes. Training still learns a few merges, here 8, on the same history text. The euro sign is then just three UTF-8 bytes, `226`, `130`, and `172`. Those bytes already have ids, so the sentence encodes and decodes back.

This is the design choice for this step: bytes cover every text, while characters from the training text do not.

## How to run the unseen-character demo

From the repository root:

```bash
python3 src/byte_bpe_tokenizer.py
```

The demo prints the character-level failure and the byte-level encode and decode of the same sentence.

## How to run the unseen-character tests

From the repository root:

```bash
python3 -m unittest tests/test_byte_bpe_tokenizer.py
```

The tests check that character BPE turns `€` into `<UNK>`, and that byte BPE encodes `€` as bytes and restores the sentence.

## Step 5: embeddings and next-token prediction

A token id is only a label. Id `258` says nothing about how the token `in` is used. This step, in `src/next_token_model.py`, lets a model learn that from text.

1. The byte-level BPE tokenizer from step 4 turns `data/england_history.txt` into ids.
2. Each training example is a window of 4 ids. Its target is the id right after the window. The window then moves one token forward, so the targets are the same text shifted one step ahead.
3. An embedding table holds one vector of 8 numbers for every token. The model looks up the vectors of the 4 input tokens.
4. The 4 vectors are joined into one, and a linear layer gives a score to every token in the vocabulary.
5. The loss measures how surprised the model is by the correct next token. Training lowers the loss by changing both the embeddings and the linear layer.
6. To generate text, the model picks a next token using its scores, adds it to the text, and repeats.

### Design choices

- **Embedding plus a linear layer.** Two learned layers are easy to follow. This step has no attention yet.
- **A context of 4 tokens.** One previous token is often too little to guess the next one. Four tokens let the model learn short phrases.
- **8 numbers per embedding.** The whole vector fits on one line, so you can compare it before and after training.
- **The same tokenizer as step 4.** It keeps its 8 merges and its vocabulary of 264 tokens.
- **CPU, 300 steps, fixed seed 42.** The demo needs no GPU and finishes in seconds. Exact numbers can differ slightly on another machine or PyTorch version.

Before training, the model picks tokens almost at random. Some of those bytes are not valid text, so the demo shows them as `�` or as escape codes.

### Limit of this step

`data/england_history.txt` has only three short paragraphs. It is meant for learning how the pieces fit together. The model mostly memorizes this text and stitches its phrases back together. A low loss here shows that memorization worked. It does not show that the model understands English or history, and the generated text can state wrong facts.

## How to run the next-token demo

This step needs PyTorch. Create a local environment once, from the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Then run the demo:

```bash
.venv/bin/python src/next_token_model.py
```

## How to run the next-token tests

```bash
.venv/bin/python -m unittest tests/test_next_token_model.py
```

The tests check the shapes, the shifted targets, that training lowers the loss and changes an embedding, and that generation is repeatable.

## Step 6: a whole book and overfitting

In step 5 the loss was measured on the same text the model learned from. That cannot tell learning apart from memorizing. This step, in `src/overfitting_demo.py`, keeps part of a book aside for checking.

### The book

`data/childs_history_of_england.txt` is *A Child's History of England* by Charles Dickens. The source is [Project Gutenberg eBook #699](https://www.gutenberg.org/ebooks/699), produced by David Price. The work is in the public domain. The Project Gutenberg header and footer were removed. The text has about 907,000 characters, or about 163,000 words.

The book was written in the 1850s. It reflects the opinions and language of its time and contains historical errors, so it is used here only as sample text.

### What the demo does

1. It cuts the book into two contiguous parts: the first 90% for training and the last 10% for validation.
2. It trains the byte-level BPE tokenizer on the train part only.
3. It trains the model from step 5 twice with the same settings: once on a tiny slice of the train part and once on the whole train part.
4. Every 100 steps it prints the train loss, the validation loss, and the gap between them.

### How to read the result

- **Tiny slice.** At first both losses fall. Soon the validation loss starts to rise while the train loss keeps falling. The model is memorizing the slice and getting worse on new text. This is called overfitting.
- **Whole train part.** Both losses fall together and the gap stays small. The patterns the model learns also work on text it has not seen.

### Design choices

- **Split before training.** The validation part is set aside first. If the tokenizer had seen it, information about the held-out text would leak into the vocabulary.
- **One contiguous cut at a paragraph break.** Neighbouring windows overlap. Shuffling them before the split would put nearly the same examples in both parts.
- **A faster BPE tokenizer.** `src/fast_bpe_tokenizer.py` extends the tokenizer from step 4. It cuts text into short chunks, such as ` king`, and processes each different chunk once, weighted by how often it occurs. Merges stay inside a chunk, so a token never spans two words. The original tokenizer is unchanged.
- **256 merges.** This gives a vocabulary of 512 tokens. Common words become single tokens, and training stays fast.
- **The same model as step 5.** It is still an embedding table and one linear layer with a context of 4 tokens. Only the amount of text changes between the two runs.
- **Shared tokenizer and validation part.** Both runs use the same vocabulary and the same validation text, so their losses can be compared.
- **A tiny slice of 4,000 characters.** It starts at the first chapter, after the table of contents. This size shows both the early improvement and the later overfitting.
- **Mini-batches.** Each of the 800 steps learns from 256 random train examples with a learning rate of 0.005. Using all examples in every step would be much slower.
- **Loss on a fixed sample.** Each loss is measured on at most 5,000 evenly spaced examples. The same examples are used every time.

### Limit of this step

The model still sees only 4 tokens and has one linear layer, so its loss stays fairly high even with the whole book. Step 7 tries attention, which can look further back.

## How to run the overfitting demo

Use the same `.venv` as in step 5. The demo takes a few seconds.

```bash
.venv/bin/python src/overfitting_demo.py
```

## How to run the overfitting tests

```bash
.venv/bin/python -m unittest tests/test_overfitting_demo.py
```

The tests check the faster tokenizer, the split, that the tokenizer learns only from the train part, and that training on very little text overfits.

## Step 7: one self-attention head

The model in steps 5 and 6 always looks at exactly 4 previous tokens and joins their vectors side by side. The model in `src/attention_model.py` looks at up to 32 tokens and learns how much attention to give each one. It uses the same book, tokenizer, and split as step 6.

### How attention works

Each token's vector is turned into three new vectors:

- **Query:** what this token is looking for.
- **Key:** what this token offers to others.
- **Value:** the information this token passes on.

1. Every query is compared with every key. A better match gives a higher score.
2. The **causal mask** sets the scores of all future tokens to minus infinity. A token that is predicting the next one must not see the answer.
3. **Softmax** turns each row of scores into weights that add up to 1. Masked tokens get a weight of exactly 0.
4. The result is a mix of the values, using those weights.

In the demo's table, each row is the token that is looking and each column is a token it looks at. Dots in the upper right are masked future tokens.

### Design choices

- **One hand-written head.** Query, key, value, mask, and softmax are written out in plain PyTorch so every step is visible.
- **Positional embeddings.** Attention on its own cannot tell the order of tokens. The model adds a learned vector for each position to the token's vector.
- **A context of 32 tokens.** This is eight times longer than before and still fast on a CPU. During training, every position in a window makes its own prediction.
- **64 numbers per embedding.** Attention needs more room than 8 numbers to compare tokens.
- **A residual connection.** The token's own vector is added to the attention result, so the model keeps the current token in view.
- **No other transformer parts.** There is one head and one layer, without a feed-forward block or layer normalization.
- **3,000 steps.** Each step uses 32 windows, which is 1,024 predictions, with the AdamW optimizer and a learning rate of 0.005.

### How the comparison is kept fair

Every model predicts the same 5,000 validation tokens. Each one sees only the tokens just before the target: 4 for the previous model and 32 for attention. This number can differ a little from the training table, because the table also counts predictions near the start of a window, where less context is available.

The demo compares three models:

- The previous model exactly as trained in step 6.
- The previous model with the same embedding size and the same training budget as the attention model.
- The attention model.

The second row matters. Beating the small model from step 6 could come only from bigger embeddings and longer training.

### What to expect

In our run the attention head clearly beat the small model from step 6. Against the previous model with the same embedding size and budget, the two were close, and the previous model was slightly ahead. The attention head used about half as many learned numbers.

One attention head is only the first building block of a transformer. Real transformers stack many heads and layers with feed-forward blocks. The generated sample from this model has some real words but little sense.

## How to run the attention demo

Use the same `.venv` as in step 5. The demo takes well under a minute on a typical laptop.

```bash
.venv/bin/python src/attention_model.py
```

## How to run the attention tests

```bash
.venv/bin/python -m unittest tests/test_attention_model.py
```

The tests check the mask, that weights add up to 1, that changing future tokens does not affect earlier predictions, that targets are shifted, that the comparison uses the same targets, and that training lowers the loss.

## Step 8: a small GPT-style transformer

One attention head was about as good as the fixed-window model. The model in `src/gpt_model.py` adds the other parts of a transformer. It uses the same book, tokenizer, and split as steps 6 and 7.

### What is inside one block

- **Multi-head attention.** Four smaller copies of the head from step 7 work side by side. Each can learn to look for something different. Their outputs are joined and mixed by one linear layer.
- **Feed-forward network.** A small two-layer network that processes each token separately. Attention moves information between tokens, and this network works on what each token collected.
- **Residual connections.** Each part adds its result to its input. The original information is kept, which makes a deeper stack easier to train.
- **Layer normalization.** Before each part, the numbers in every token's vector are brought to a similar scale. This keeps training steady.

The full model is: token and position embeddings, 3 blocks in a row, a final layer normalization, and a linear output layer.

### Design choices

- **Reuse the head from step 7.** Each of the 4 heads is the same `CausalSelfAttention` class with a shorter output of 16 numbers. Running heads one by one is easier to read than the faster batched version used in real libraries.
- **3 blocks and 4 heads.** This is enough to show the benefit of a transformer while the demo still finishes in about a minute on a laptop CPU.
- **The same context and embedding size as step 7.** The model sees 32 tokens and uses 64 numbers per token.
- **Layer normalization before each part.** This is the common modern layout. The feed-forward network widens each vector four times and uses the GELU activation.
- **The same training loop as step 7.** 3,000 steps, 1,024 predictions per step, AdamW, and a learning rate of 0.005. There is no dropout and no learning-rate schedule.
- **The same way of generating text.** Every sample is drawn from the model's full probabilities, as in the earlier steps.

### Comparison

All four models predict the same 5,000 validation tokens used in step 7. The last three get the same embedding size and training budget.

In our run the small GPT reached a validation loss of about 2.97, compared with about 3.43 for the fixed-window model and 3.44 for one attention head. The GPT also has more learned numbers, about 218,000 against 164,000 and 80,000, so part of the gain may come from its size.

### Limits

- The gap between train and validation loss grows during training. The model is starting to overfit this one book.
- The generated text has more real words and short phrases than before, but it still has little meaning. The model is tiny and has read only one book.

## How to run the GPT demo

Use the same `.venv` as in step 5. The demo also retrains the earlier models for the comparison.

```bash
.venv/bin/python src/gpt_model.py
```

## How to run the GPT tests

```bash
.venv/bin/python -m unittest tests/test_gpt_model.py
```

The tests check the shapes, the stack of blocks, that every head hides future tokens, the residual connections, that future tokens do not affect earlier predictions, that training lowers the loss, and generation.

## Step 9: an author detector

`src/author_detector.py` guesses whether a passage was written by Charles Dickens, Jane Austen, or Arthur Conan Doyle. Each author gets a small GPT of their own. A model that learned one author's writing should be less surprised by new text from that author, so the model with the lowest loss on the passage wins.

### The books

All 15 books are public-domain fiction from Project Gutenberg. The cleaned text is in `data/authors`.

| Author | Training books | Test books |
| --- | --- | --- |
| Charles Dickens | [Great Expectations](https://www.gutenberg.org/ebooks/1400), [Oliver Twist](https://www.gutenberg.org/ebooks/730), [David Copperfield](https://www.gutenberg.org/ebooks/766) | [A Tale of Two Cities](https://www.gutenberg.org/ebooks/98), [Hard Times](https://www.gutenberg.org/ebooks/786) |
| Jane Austen | [Emma](https://www.gutenberg.org/ebooks/158), [Sense and Sensibility](https://www.gutenberg.org/ebooks/161), [Mansfield Park](https://www.gutenberg.org/ebooks/141) | [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342), [Persuasion](https://www.gutenberg.org/ebooks/105) |
| Arthur Conan Doyle | [The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661), [The Memoirs of Sherlock Holmes](https://www.gutenberg.org/ebooks/834), [The White Company](https://www.gutenberg.org/ebooks/903) | [The Hound of the Baskervilles](https://www.gutenberg.org/ebooks/2852), [The Lost World](https://www.gutenberg.org/ebooks/139) |

Thanks to Project Gutenberg and the volunteers who produced these ebooks. Their credits are listed on the linked pages.

### Design choices

- **Whole books held out.** Passages from the same book share names, places, and plot. Testing on separate books shows whether the detector works on unseen writing.
- **Cleaning.** `src/author_corpus.py` removes the Gutenberg header and footer, title pages, contents, prefaces, chapter headings, illustration captions, and layout markup. Each paragraph becomes one line.
- **Normalization.** Editions use different quote marks and dashes. Some put speech in single quotes and others in double quotes. To stop the models from learning an editor's habits, every quote mark becomes `'`, every dash becomes `--`, accents are removed, and spacing is made uniform. Passages given to the command line go through the same function.
- **One shared tokenizer.** The byte-level BPE tokenizer learns 512 merges from the training books only. Shared tokens make the losses of the three models comparable.
- **Equal data.** The first 400,000 characters of each training book are used, and then every book is cut to the same number of tokens.
- **Equal budget.** Each author gets the GPT from step 8 with the same starting weights, 2,000 steps, and the same learning rate. The settings were chosen before looking at the test results.
- **Scoring.** A passage is cut into windows of 32 tokens. The loss is the average over every token after the first.
- **Test passages.** 100 evenly spaced passages of 200 tokens, roughly 100 words, from each test book.
- **Baseline.** A token-frequency model counts how often each author uses each token and ignores word order. It uses the same data and the same lowest-loss rule. It shows how much the GPT adds beyond simple word choice.
- **Local checkpoints.** The tokenizer and the three models are saved in `checkpoints/`, which Git ignores.

### Results from our run

| Method | Accuracy on 600 passages |
| --- | --- |
| One GPT per author | 81.3% |
| Token-frequency baseline | 73.7% |
| Random guessing | 33.3% |

| True author \ Predicted | Dickens | Austen | Doyle |
| --- | --- | --- | --- |
| Dickens | 118 | 17 | 65 |
| Austen | 4 | 192 | 4 |
| Doyle | 14 | 8 | 178 |

The GPT models beat the baseline by about 8 points, but most of the accuracy is already available from token frequencies alone. On *The Lost World* the baseline was slightly better (86% against 83%). Dickens was the hardest: 72% on *Hard Times* and 46% on *A Tale of Two Cities*.

### Limits

- **Only three authors.** The detector always picks one of them, even for text by someone else.
- **Few books.** Two test books per author give a rough estimate. One unusual book, such as *A Tale of Two Cities*, moves the result a lot.
- **Topic and era are mixed with style.** The three authors wrote in different decades about different subjects. *The Hound of the Baskervilles* shares characters with two training books. Some edition habits, such as spelling, may remain after normalization.
- **Raw losses are compared directly.** A model trained on more varied writing can have a higher loss on everything, which may explain part of the weak Dickens result. This step has no calibration. Step 10 tries one.
- **Short passages are less reliable.** Accuracy was measured on 200-token passages.
- **One run.** The models were trained once with one seed and were not tuned.

## How to run the author detector

Training and evaluation take about a minute on an Apple silicon laptop.

```bash
.venv/bin/python src/author_detector.py train
```

Then give it a passage, or a file that contains one:

```bash
.venv/bin/python src/author_detector.py predict "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters."
.venv/bin/python src/author_detector.py predict --file passage.txt
```

To download and clean the books again:

```bash
python3 src/author_corpus.py
```

## How to run the author detector tests

```bash
.venv/bin/python -m unittest tests/test_author_detector.py
```

The tests check cleaning, normalization, separate test books, equal data, scoring, the baseline, the metrics, saving and loading, and the prediction command. They also check that the default score still uses the current windows, and that overlapping windows see the text just before the old window. They use tiny models and do not need the saved checkpoints.

## Step 10: a loss correction for each model

In step 9 many Dickens passages were given to Doyle. `src/author_calibration.py` checks whether adding one fixed number to each model's loss reduces that imbalance. The models themselves are not retrained.

### Calibration books

These public-domain books from Project Gutenberg are used only to fit the correction. They are stored in `data/authors/calibration`.

- Charles Dickens: [Bleak House](https://www.gutenberg.org/ebooks/1023)
- Jane Austen: [Northanger Abbey](https://www.gutenberg.org/ebooks/121)
- Arthur Conan Doyle: [The Sign of the Four](https://www.gutenberg.org/ebooks/2097)

### Design choices

- **One number per model.** The corrected loss is the raw loss plus that model's correction. The lowest corrected loss wins.
- **Separate books.** The correction is fitted on 200 passages from each calibration book. The test books play no part in fitting it or in deciding whether to keep it.
- **Fitting.** The corrections are chosen so that the true author gets a high probability on the calibration passages. A small penalty keeps them close to zero.
- **Keep only if it helps.** Each calibration book is cut into 5 contiguous parts. The correction is fitted on four parts and checked on the fifth, in turn. It is kept only if this cross-validated accuracy is higher than the accuracy without it.
- **One look at the test books.** The method and its settings were fixed before the test evaluation.
- **Saved next to the models.** The correction goes to `checkpoints/author_detector/correction.json`, and `predict` uses it. Retraining the models deletes it.

### Results from our run

On the calibration books accuracy went from 81.5% to 82.2%, so the correction was kept: Dickens −0.027, Austen −0.021, Doyle +0.047.

| Test book | Before | After |
| --- | --- | --- |
| A Tale of Two Cities | 46% | 62% |
| Hard Times | 72% | 80% |
| Pride and Prejudice | 98% | 98% |
| Persuasion | 94% | 96% |
| The Hound of the Baskervilles | 95% | 89% |
| The Lost World | 83% | 72% |
| All 600 passages | 81.3% | 82.8% |

| True author \ Predicted (after) | Dickens | Austen | Doyle |
| --- | --- | --- | --- |
| Dickens | 142 | 23 | 35 |
| Austen | 5 | 194 | 1 |
| Doyle | 27 | 12 | 161 |

The overall gain is small: 9 more correct passages out of 600. The correction mostly moves answers from Doyle to Dickens. Dickens improves from 118 to 142 correct passages, and Doyle drops from 178 to 161. With so few books, a gain of this size is not convincing evidence that the correction is better.

### Limits

- One calibration book per author is very little. The correction reflects the quirks of those three books. The Doyle book is a Sherlock Holmes story, and the non-Holmes test book *The Lost World* lost the most.
- Cross-validation inside the same books is easier than a new book, so it can be too optimistic.
- The calibration losses do not show that the Dickens model is worse on everything. On the calibration books the Doyle model was close behind it on Dickens text.
- The test results from step 9 were known before this step was planned, which is why the method was fixed in advance.

## How to run the calibration

Train the detector from step 9 first. The calibration itself takes a few seconds.

```bash
.venv/bin/python src/author_calibration.py
```

To go back to raw losses, delete `checkpoints/author_detector/correction.json`.

## How to run the calibration tests

```bash
.venv/bin/python -m unittest tests/test_author_calibration.py
```

The tests check the calibration books, that the correction offsets a biased model, that a useless correction is dropped, and that `predict` uses the saved correction.

## Step 11: more varied training books

Imagine learning to recognise a writer from only three of their novels. You may remember the characters and places of those novels more than the way the writer writes. Reading shorter pieces of seven novels might teach you more about the writer. `src/author_diversity.py` tries this with the author detector.

### The extra books

Ten more public-domain works from Project Gutenberg join the nine training books of step 9. They are stored in `data/authors/extra`.

| Author | Added training books | Training books in total |
| --- | --- | --- |
| Charles Dickens | [The Pickwick Papers](https://www.gutenberg.org/ebooks/580), [Dombey and Son](https://www.gutenberg.org/ebooks/821), [Little Dorrit](https://www.gutenberg.org/ebooks/963), [Our Mutual Friend](https://www.gutenberg.org/ebooks/883) | 7 |
| Jane Austen | [Lady Susan](https://www.gutenberg.org/ebooks/946), [Love and Freindship](https://www.gutenberg.org/ebooks/1212) | 5 |
| Arthur Conan Doyle | [The Firm of Girdlestone](https://www.gutenberg.org/ebooks/13152), [Rodney Stone](https://www.gutenberg.org/ebooks/5148), [The Tragedy of the Korosko](https://www.gutenberg.org/ebooks/12555), [A Duet, with an Occasional Chorus](https://www.gutenberg.org/ebooks/5260) | 7 |

All four new Doyle books are outside the Sherlock Holmes series, so Holmes drops from two thirds of his training text to about 29%. The new books cover business, boxing, adventure, and married life. *The Poison Belt* was left out because it shares characters with the test book *The Lost World*. All six finished Austen novels were already in use, so her additions are shorter early works. The *Love and Freindship* volume also holds other pieces she wrote as a teenager.

### Design choices

- **Only the mix changes.** The tokenizer, the model, the 2,000 training steps, and the seed are the same as in step 9.
- **Same amount of text.** Each author still gets 451,365 tokens. The text is shared as evenly as possible across that author's books. A short book gives all it has, and the others split the rest.
- **Same test.** The six test books and the 600 test passages are unchanged, and none of them is used for training or calibration. A test checks that the test files stay byte for byte the same.
- **Same calibration rule.** Each set of models gets its own correction from step 10, kept only if it helps on the calibration books.
- **Books chosen in advance.** The extra books were picked before training and were not changed after seeing the results.
- **Several seeds.** A seed fixes the random start of training. Repeating both trainings with other seeds shows whether a difference is just one lucky start.
- **Old models are kept.** The new models go to `checkpoints/author_detector_diverse`. The old ones stay in `checkpoints/author_detector`, and `predict` still uses them by default.
- **Only openings are stored.** At most the first 250,000 characters of each extra book are kept, which is enough for its share.

### Results from our run

On the calibration books the new models scored 80.7% both with and without a correction, so the correction was dropped. Their calibrated column therefore repeats the raw one. The old models scored 81.5% there before calibration.

| Test passages | Old, raw | New, raw | Old, calibrated | New, calibrated |
| --- | --- | --- | --- | --- |
| All 600 | 81.3% | 84.7% | 82.8% | 84.7% |
| Dickens | 59.0% | 73.0% | 71.0% | 73.0% |
| Austen | 96.0% | 94.5% | 97.0% | 94.5% |
| Doyle | 89.0% | 86.5% | 80.5% | 86.5% |

| Test book | Old, raw | New, raw | Old, calibrated | New, calibrated |
| --- | --- | --- | --- | --- |
| A Tale of Two Cities | 46% | 71% | 62% | 71% |
| Hard Times | 72% | 75% | 80% | 75% |
| Pride and Prejudice | 98% | 97% | 98% | 97% |
| Persuasion | 94% | 92% | 96% | 92% |
| The Hound of the Baskervilles | 95% | 87% | 89% | 87% |
| The Lost World | 83% | 86% | 72% | 86% |

| True author \ Predicted (new) | Dickens | Austen | Doyle |
| --- | --- | --- | --- |
| Dickens | 146 | 15 | 39 |
| Austen | 6 | 189 | 5 |
| Doyle | 19 | 8 | 173 |

Applying the dropped correction anyway would give 84.5% overall: Dickens 78.5%, Austen 95.5%, Doyle 79.5%. The token-frequency baseline fell from 73.7% to 71.2% with the new mix.

The same comparison averaged over five seeds (42 to 46):

| Mean over 5 seeds | Old, raw | New, raw | Old, calibrated | New, calibrated |
| --- | --- | --- | --- | --- |
| All 600 | 80.5% | 83.2% | 81.5% | 83.9% |
| Dickens | 59.1% | 67.4% | 67.0% | 74.0% |
| Austen | 93.4% | 94.2% | 93.6% | 94.2% |
| Doyle | 88.9% | 88.1% | 83.9% | 83.6% |

Without calibration the new mix was ahead on four seeds and tied on one. With calibration it was ahead on all five.

### Is the gain meaningful?

The gain on these six books holds up across training seeds, but it is weak evidence that the detector is better on new books in general.

- **Most of it comes from one book.** Without calibration the new models got 20 more passages right. *A Tale of Two Cities* alone added 25, so the other five books together lost 5. With calibration the gain is 11 passages, 9 of them from that same book.
- **Even an optimistic test is unsure.** The McNemar test compares the passages that only one detector got right. It gives p = 0.085 without calibration and p = 0.36 with it. Both are above the usual 0.05 line. This test also treats the 600 passages as independent, although passages from one book are alike, so the real evidence is weaker still.
- **The main run flatters Dickens.** Without calibration its gain for Dickens is 14 points, and the average over five seeds is about 8. The small drops for Austen and Doyle in the main run mostly disappear in the average.
- **Dickens is where the change shows.** He gains 7 to 8 points on average. There are only two Dickens test books, and the per-book split was recorded for the main run only.
- **The calibration books did not improve.** Raw accuracy there went from 81.5% to 80.7%.

### Limits

- Six test books are too few for a firm conclusion, and this is the third experiment measured on them. Each new idea chosen after seeing their results makes them a little less independent.
- The wider mix also changes the topics. Less Holmes text probably explains the drop on *The Hound of the Baskervilles*.
- Austen's early works are comic letters with unusual spelling, so they add a different kind of variety from the other authors' novels.
- All three authors' training changed at once, so this experiment cannot say which author's new books caused the change.
- Whether the correction is kept depends on the seed. The main run dropped it, and other seeds kept it.

## How to run the diversity experiment

Train the detector from step 9 first. This step takes about a minute.

```bash
.venv/bin/python src/author_diversity.py
```

To print the comparison again without retraining, or to repeat both trainings with four more seeds (about two minutes per seed):

```bash
.venv/bin/python src/author_diversity.py --reuse
.venv/bin/python src/author_diversity.py --reuse --extra-seeds 4
```

To ask both detectors about the same passage:

```bash
head -n 2 data/authors/test/dickens/a_tale_of_two_cities.txt > /tmp/passage.txt
.venv/bin/python src/author_detector.py predict --file /tmp/passage.txt
.venv/bin/python src/author_detector.py predict --diverse --file /tmp/passage.txt
```

To go back to the old detector, leave out `--diverse` or delete `checkpoints/author_detector_diverse`.

## How to run the diversity tests

```bash
.venv/bin/python -m unittest tests/test_author_diversity.py
```

The tests check that the extra books are clean and separate from the held-out books, that the test books are unchanged, that every author gets the same amount of text, and that a run leaves the old checkpoints untouched.

## Step 12: a fair test on fresh books

If you practise on the same exam questions again and again, a better score may only mean that you know those questions. Steps 9, 10, and 11 all used the same six test books. `src/author_fresh_test.py` gives both detectors an exam neither has seen.

### The fresh books

Twenty public-domain works from Project Gutenberg, ten per author, were chosen before any model scored them. None was used in an earlier step. Austen is left out because all her finished novels are already in use, but the detector can still answer "Austen".

- **Charles Dickens:** all five remaining novels, [Nicholas Nickleby](https://www.gutenberg.org/ebooks/967), [The Old Curiosity Shop](https://www.gutenberg.org/ebooks/700), [Barnaby Rudge](https://www.gutenberg.org/ebooks/917), [Martin Chuzzlewit](https://www.gutenberg.org/ebooks/968), and [The Mystery of Edwin Drood](https://www.gutenberg.org/ebooks/564), and his five Christmas novellas, [A Christmas Carol](https://www.gutenberg.org/ebooks/46), [The Chimes](https://www.gutenberg.org/ebooks/653), [The Cricket on the Hearth](https://www.gutenberg.org/ebooks/678), [The Battle of Life](https://www.gutenberg.org/ebooks/676), and [The Haunted Man](https://www.gutenberg.org/ebooks/644).
- **Arthur Conan Doyle:** eight standalone novels and novellas, [Micah Clarke](https://www.gutenberg.org/ebooks/9504), [The Refugees](https://www.gutenberg.org/ebooks/11413), [Uncle Bernac](https://www.gutenberg.org/ebooks/10581), [The Mystery of Cloomber](https://www.gutenberg.org/ebooks/7964), [The Doings of Raffles Haw](https://www.gutenberg.org/ebooks/8394), [Beyond the City](https://www.gutenberg.org/ebooks/356), [The Parasite](https://www.gutenberg.org/ebooks/355), and [The Great Shadow](https://www.gutenberg.org/ebooks/11656), and two story collections, [Round the Red Lamp](https://www.gutenberg.org/ebooks/423) and [The Captain of the Polestar](https://www.gutenberg.org/ebooks/294).

### Success criterion

This rule was also fixed before the test was run. The main comparison is between the two detectors as `predict` uses them: the old one with its correction from step 10, and the diverse one as configured in step 11, which in our run means without a correction.

Switch to the diverse detector only if both are true. Otherwise keep the old one.

1. Its accuracy is at least **2 percentage points** higher, averaged over the 20 books.
2. A book-level test gives **p < 0.05**.

The same comparison with both corrections switched off is reported for interest and does not affect the decision.

### Design choices

- **One book is one vote.** Passages from the same book are alike, so 2,000 passages are much less evidence than 2,000 independent answers. The test looks only at the 20 differences, one per book.
- **Permutation test.** Suppose the two detectors are equally good. Then each book's difference could just as well point the other way. The test tries every possible way of flipping the signs of the 20 differences and counts how often the total is at least as large as the one observed. That share is the p-value.
- **No shared characters.** Sherlock Holmes, Professor Challenger, and *Sir Nigel* (a prequel to *The White Company*) are excluded. *The Exploits of Brigadier Gerard* is excluded because Gerard also appears in *Uncle Bernac*. From *The Great Shadow* volume only the title novella is used. Two stories are dropped from *The Captain of the Polestar*: one that Doyle reused in *The Mystery of Cloomber* and one that parodies other writers.
- **Excerpts from the whole book.** `data/authors/fresh` holds ten excerpts of 8,000 characters spread evenly over each book. Ten passages of 200 tokens come from each excerpt, so every book has 100 passages.
- **Nothing changes on disk.** The script only reads the saved models and corrections.

### Results from our run

| Mean accuracy | Old, configured | Diverse, configured | Old, raw | Diverse, raw |
| --- | --- | --- | --- | --- |
| All 20 books | 78.85% | 82.5% | 79.5% | 82.5% |
| Dickens | 83.1% | 80.0% | 74.4% | 80.0% |
| Doyle | 74.6% | 85.0% | 84.6% | 85.0% |

| Comparison | Mean change | Diverse better | Diverse worse | Tied | p |
| --- | --- | --- | --- | --- | --- |
| As configured (decides) | +3.65 points | 12 | 8 | 0 | 0.12 |
| Without calibration | +3.0 points | 11 | 8 | 1 | 0.10 |

**The criterion is not met, so the old detector stays the default.** The gain is large enough, but it is too uneven across books to rule out chance. The comparison without calibration would not have passed either.

| Book | Author | Old, configured | Diverse, configured | Old, raw | Diverse, raw |
| --- | --- | --- | --- | --- | --- |
| Nicholas Nickleby | Dickens | 75% | 69% | 68% | 69% |
| The Old Curiosity Shop | Dickens | 83% | 78% | 73% | 78% |
| Barnaby Rudge | Dickens | 81% | 80% | 66% | 80% |
| Martin Chuzzlewit | Dickens | 76% | 91% | 72% | 91% |
| The Mystery of Edwin Drood | Dickens | 85% | 80% | 70% | 80% |
| A Christmas Carol | Dickens | 88% | 82% | 79% | 82% |
| The Chimes | Dickens | 95% | 84% | 89% | 84% |
| The Cricket on the Hearth | Dickens | 82% | 71% | 76% | 71% |
| The Battle of Life | Dickens | 84% | 82% | 77% | 82% |
| The Haunted Man | Dickens | 82% | 83% | 74% | 83% |
| Micah Clarke | Doyle | 88% | 89% | 93% | 89% |
| The Refugees | Doyle | 88% | 94% | 94% | 94% |
| Uncle Bernac | Doyle | 83% | 87% | 89% | 87% |
| The Mystery of Cloomber | Doyle | 66% | 74% | 80% | 74% |
| The Doings of Raffles Haw | Doyle | 73% | 84% | 85% | 84% |
| Beyond the City | Doyle | 59% | 86% | 70% | 86% |
| The Parasite | Doyle | 71% | 78% | 85% | 78% |
| The Great Shadow | Doyle | 79% | 95% | 87% | 95% |
| Round the Red Lamp | Doyle | 79% | 89% | 88% | 89% |
| The Captain of the Polestar | Doyle | 60% | 74% | 75% | 74% |

These observations were made after seeing the results:

- The evidence leans towards the diverse detector. Failing the test means the gain is unproven. It does not show that the old detector is better.
- In the main comparison the diverse detector won on all ten Doyle books and lost on eight Dickens books. Most of that split comes from the old correction, which moves answers from Doyle to Dickens. On these books the correction lowered the old detector from 79.5% to 78.85%.
- Without calibration the gain is mostly on Dickens (+5.6 points), as in step 11. More non-Holmes training text barely changed Doyle (+0.4 points).
- The old detector recognised Dickens much better here than on the six earlier test books (74.4% against 59.0% raw). *A Tale of Two Cities* looks like an unusually hard book.

### Limits

- Twenty books are still few. A real gain of about 3 points often fails a test of this size.
- Only the saved models from one training seed were compared.
- There are no fresh Austen books, and no Sherlock Holmes stories, where the old detector may have an advantage.
- Half of the Dickens books are Christmas novellas, which are alike in mood and period. *Uncle Bernac* and *The Great Shadow* both involve Napoleon.
- These books have now been seen. A later change chosen because of these results needs new books again.

## How to run the fresh test

The models from steps 9 and 11 must exist. The test takes under ten seconds.

```bash
.venv/bin/python src/author_fresh_test.py
```

## How to run the fresh test's tests

```bash
.venv/bin/python -m unittest tests/test_author_fresh_test.py
```

The tests check that the books and the criterion are the ones fixed in advance, that the books do not overlap earlier ones, that the permutation test is right, and that only the configured comparison decides.

## Step 13: packaging the detector for Hugging Face

`release/classic-author-detector` holds everything another person needs to run the detector kept in step 12: the weights, the tokenizer, the calibration, one inference script, and a model card (`README.md`) that explains what the model is for and how well it works.

### Design choices

- **safetensors.** This format stores only numbers, so loading it cannot run hidden code. The three models share one file, and each weight name starts with the author's name.
- **One standalone script.** `inference.py` repeats the small amount of code needed for prediction, so the folder works without the rest of this repository.
- **Checked on export.** `src/export_release.py` compares the exported detector with the original on 130 passages and stops if they differ.
- **Generated files stay local.** Git ignores the weights, config, tokenizer, and calibration in the release folder. The export script recreates them from `checkpoints/author_detector`.
- **Nothing is uploaded by the script.** It only writes local files.
- **Published release.** The detector is public at [KassandraToon/classic-author-detector](https://huggingface.co/KassandraToon/classic-author-detector) under the MIT license, which is stored in `release/classic-author-detector/LICENSE`. The model card there links back to this repository.

## How to export the release

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/export_release.py
head -n 6 data/authors/test/austen/pride_and_prejudice.txt > /tmp/passage.txt
.venv/bin/python release/classic-author-detector/inference.py --file /tmp/passage.txt
```

## How to run the export tests

```bash
.venv/bin/python -m unittest tests/test_export_release.py
```

## Step 14: overlapping scoring windows

Imagine reading a book through a small window that can show only 32 tokens. The published detector slides that window forward by a whole window each time. When a new window starts, the first tokens in it are scored almost alone. The words just before the window are hidden, even though the model is allowed to look at 32 tokens.

This step tries a smaller step. The window still shows 32 tokens, but it moves only 16 tokens at a time. A token that used to sit at the start of a new window is now scored with the 16 tokens just before that window. Each token is still scored once. The three models, the tokenizer, and the correction stay as they were. Nothing is retrained.

### Design choices

- **The current score stays.** `predict` still uses the published non-overlapping windows unless you ask for `--overlap`. Older results stay reproducible.
- **Step of 16 tokens.** Half the context is a usual sliding-window step. It was chosen before any fresh book was scored with overlapping windows.
- **Same books as the last detector test.** The 20 fresh books from step 12 are used again. Each book counts as one observation.
- **Same kind of rule as step 12.** Keep overlapping windows only if the published detector, with its correction, gains at least 2 percentage points per book on average, and a book-level sign-flip test gives p < 0.05. Otherwise keep the current windows.
- **The published detector only.** The comparison is the current published detector with the current windows against the same detector with overlapping windows.

### Results from our run

| Mean accuracy | Current windows | Overlapping windows |
| --- | --- | --- |
| All 20 books | 78.85% | 79.00% |
| Dickens | 83.1% | 82.8% |
| Doyle | 74.6% | 75.2% |

| Comparison | Mean change | Overlap better | Overlap worse | Tied | p |
| --- | --- | --- | --- | --- | --- |
| Published detector (decides) | +0.15 points | 8 | 7 | 5 | 0.835 |

**The criterion is not met, so the current windows stay the default.** Overlapping windows help a token see more of the text just before it, but on these books that extra context barely changes the author guesses.

| Book | Author | Current | Overlap |
| --- | --- | --- | --- |
| Nicholas Nickleby | Dickens | 75% | 74% |
| The Old Curiosity Shop | Dickens | 83% | 83% |
| Barnaby Rudge | Dickens | 81% | 79% |
| Martin Chuzzlewit | Dickens | 76% | 78% |
| The Mystery of Edwin Drood | Dickens | 85% | 80% |
| A Christmas Carol | Dickens | 88% | 88% |
| The Chimes | Dickens | 95% | 95% |
| The Cricket on the Hearth | Dickens | 82% | 83% |
| The Battle of Life | Dickens | 84% | 82% |
| The Haunted Man | Dickens | 82% | 86% |
| Micah Clarke | Doyle | 88% | 91% |
| The Refugees | Doyle | 88% | 88% |
| Uncle Bernac | Doyle | 83% | 82% |
| The Mystery of Cloomber | Doyle | 66% | 68% |
| The Doings of Raffles Haw | Doyle | 73% | 74% |
| Beyond the City | Doyle | 59% | 57% |
| The Parasite | Doyle | 71% | 74% |
| The Great Shadow | Doyle | 79% | 78% |
| Round the Red Lamp | Doyle | 79% | 79% |
| The Captain of the Polestar | Doyle | 60% | 61% |

These observations were made after seeing the results:

- The gain is 3 more correct passages out of 2,000. Five books did not change at all.
- Dickens lost a little and Doyle gained a little. The change is not a clear win for either author.
- These 20 books had already been used in step 12. They can still compare two scoring methods that were fixed before this look, but a later change chosen because of these numbers would need new books.

### Limits

- A step of 16 still leaves some tokens with less than a full 32 tokens of earlier text. A step of 1 would give every token the longest context the model allows, and would also be slower.
- The correction was fitted with the current windows. It was left unchanged so that only the windows differ.
- The published Hugging Face script still scores with the current windows.

## How to run the overlapping-window test

The published models from steps 9 and 10 must exist. The test takes about ten seconds.

```bash
.venv/bin/python src/author_overlap_test.py
```

To score one passage with overlapping windows, while the default stays the current windows:

```bash
.venv/bin/python src/author_detector.py predict --overlap --file passage.txt
```

## How to run the overlapping-window tests

```bash
.venv/bin/python -m unittest tests/test_author_overlap_test.py
```

The tests check that the window step and the criterion are the ones fixed in advance, that overlapping windows see the text just before the old window, that each token is still scored once, and that only the fixed criterion decides.

## How to run all tests

```bash
.venv/bin/python -m unittest discover -s tests
```

If PyTorch is not installed, the tests that need it are skipped and the tokenizer tests still run.
