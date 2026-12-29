# Tokenisation

This project has tiny tokenizers written in Python: a word tokenizer, a character-level BPE tokenizer, and a byte-level BPE tokenizer. None of them trains a language model, and none of them uses an outside tokenizer library.

## Current design decisions

- Words are the simplest split. The tokenizer cuts text on whitespace, so each word is one token.
- The vocabulary is built from the training text. Only words that appear in that text get ids.
- A larger text lowers unseen words. More training text means more known words, so fewer later words become unknown.
- An unseen word is still `<UNK>` in the word tokenizer. A bigger vocabulary does not create an id for a word that never appeared.
- BPE starts from characters and learns frequent pairs. The training run uses a small fixed number of merges, 12, so the demo stays readable.
- An unseen word in BPE is split into known pieces. It does not become one `<UNK>` token when its characters were seen in training.
- Bytes cover every text, while characters from the training text do not. Byte-level BPE starts from the 256 bytes, so an unseen character becomes bytes and can be decoded back. Character-level BPE turns that same unseen character into `<UNK>`.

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
