# Tokenisation

This project is a tiny word tokenizer written in Python. It does not train a model, and it does not use an outside tokenizer library.

## Current design decisions

- Words are the simplest split. The tokenizer cuts text on whitespace, so each word is one token.
- The vocabulary is built from the training text. Only words that appear in that text get ids.
- A larger text lowers unseen words. More training text means more known words, so fewer later words become unknown.
- An unseen word is still `<UNK>`. A bigger vocabulary does not create an id for a word that never appeared.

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
