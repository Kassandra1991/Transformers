"""A tiny word tokenizer written by hand.

This file does not train a model and does not use an external tokenizer
library. It only splits text on whitespace and maps each word to an id.
"""

from pathlib import Path


class Vocabulary:
    """Maps words to integer ids.

    Id 0 is reserved for the special token <UNK>. The first new word gets
    id 1, the next new word gets id 2, and so on.
    """

    UNK = "<UNK>"
    UNK_ID = 0

    def __init__(self):
        self.word_to_id = {self.UNK: self.UNK_ID}
        self.id_to_word = {self.UNK_ID: self.UNK}
        self.next_id = 1

    def add(self, word):
        """Store a word if it is new. Return its id."""
        if word not in self.word_to_id:
            self.word_to_id[word] = self.next_id
            self.id_to_word[self.next_id] = word
            self.next_id += 1
        return self.word_to_id[word]

    def build(self, text):
        """Add every word from text to the vocabulary."""
        for word in text.split():
            self.add(word)

    def encode(self, text):
        """Turn text into a list of ids.

        Split on whitespace. A word that is already in the vocabulary keeps
        its id. A word that was never added becomes <UNK> (id 0).
        An unknown word cannot be restored later: decode can only write
        <UNK>, because the original word was never stored.
        """
        ids = []
        for word in text.split():
            # Unknown words collapse to <UNK>. The original word is lost.
            ids.append(self.word_to_id.get(word, self.UNK_ID))
        return ids

    def decode(self, ids):
        """Turn a list of ids back into text.

        If an id is 0, the token is <UNK>. The original unknown word cannot
        be restored, because it was never stored in the vocabulary.
        """
        words = []
        for token_id in ids:
            words.append(self.id_to_word.get(token_id, self.UNK))
        return " ".join(words)

    def size(self):
        """Return how many tokens are in the vocabulary, including <UNK>."""
        return len(self.word_to_id)


def repo_root():
    """Return the repository root, one folder above src/."""
    return Path(__file__).resolve().parents[1]


def load_text(path):
    """Read a UTF-8 text file."""
    return Path(path).read_text(encoding="utf-8")


def run_demo():
    """Build a vocabulary from one sentence and encode two sentences."""
    vocab = Vocabulary()
    vocab.build("The cat sat")

    known = "The cat sat"
    unseen = "The dog sat"

    print("Vocabulary from:", known)
    print("word -> id:", vocab.word_to_id)
    print()
    print("encode:", known)
    print(vocab.encode(known))
    print("decode:", vocab.decode(vocab.encode(known)))
    print()
    print("encode:", unseen)
    print(vocab.encode(unseen))
    print("decode:", vocab.decode(vocab.encode(unseen)))
    print("Note: 'dog' was never in the vocabulary, so it became <UNK>")
    print("and decode cannot restore the word 'dog'.")


def run_history_demo():
    """Build a vocabulary from the England history file and encode two sentences."""
    history_path = repo_root() / "data" / "england_history.txt"
    text = load_text(history_path)

    vocab = Vocabulary()
    vocab.build(text)

    # Every word in this sentence appears in the history file.
    known = "Harold became king"
    # "spaceship" does not appear in the history file.
    unseen = "Harold became spaceship"

    known_ids = vocab.encode(known)
    unseen_ids = vocab.encode(unseen)

    print("Vocabulary from:", history_path.name)
    print("vocabulary size:", vocab.size())
    print()
    print("encode:", known)
    print(known_ids)
    print("decode:", vocab.decode(known_ids))
    print()
    print("encode:", unseen)
    print(unseen_ids)
    print("decode:", vocab.decode(unseen_ids))
    print("Note: 'spaceship' is absent from the text, so it became <UNK>")
    print("and decode cannot restore the word 'spaceship'.")


if __name__ == "__main__":
    run_demo()
    print()
    print("---")
    print()
    run_history_demo()
