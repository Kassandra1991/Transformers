"""Download and clean the books used by the author detector.

The cleaned books are already stored in data/authors, so this script
only needs to run if you want to rebuild them.
"""

import re
import time
import unicodedata
import urllib.request

from bpe_tokenizer import repo_root


CORPUS_DIR = repo_root() / "data" / "authors"

AUTHORS = {
    "dickens": "Charles Dickens",
    "austen": "Jane Austen",
    "doyle": "Arthur Conan Doyle",
}

# (author, split, Gutenberg number, title, first words of the story)
# Everything before the first words is a title page, contents, or preface.
BOOKS = [
    ("dickens", "train", 1400, "Great Expectations", "My father’s family name"),
    ("dickens", "train", 730, "Oliver Twist", "Among other public buildings"),
    ("dickens", "train", 766, "David Copperfield", "Whether I shall turn out"),
    ("dickens", "test", 98, "A Tale of Two Cities", "It was the best of times"),
    ("dickens", "test", 786, "Hard Times", "‘NOW, what I want is, Facts."),
    ("austen", "train", 158, "Emma", "Emma Woodhouse, handsome"),
    ("austen", "train", 161, "Sense and Sensibility", "The family of Dashwood"),
    ("austen", "train", 141, "Mansfield Park", "About thirty years ago Miss Maria Ward"),
    ("austen", "test", 1342, "Pride and Prejudice", "It is a truth universally"),
    ("austen", "test", 105, "Persuasion", "Sir Walter Elliot, of Kellynch Hall"),
    ("doyle", "train", 1661, "The Adventures of Sherlock Holmes", "To Sherlock Holmes she is always"),
    ("doyle", "train", 834, "The Memoirs of Sherlock Holmes", "I am afraid, Watson, that I shall"),
    ("doyle", "train", 903, "The White Company", "The great bell of Beaulieu"),
    ("doyle", "test", 2852, "The Hound of the Baskervilles", "Mr. Sherlock Holmes, who was usually"),
    ("doyle", "test", 139, "The Lost World", "Mr. Hungerton, her father"),
    # Step 10: one more book per author, used only to fit the loss correction.
    ("dickens", "calibration", 1023, "Bleak House", "London. Michaelmas term"),
    ("austen", "calibration", 121, "Northanger Abbey", "No one who had ever seen"),
    ("doyle", "calibration", 2097, "The Sign of the Four", "Sherlock Holmes took his bottle"),
    # Step 11: extra training books for a more varied mix.
    ("dickens", "extra", 580, "The Pickwick Papers", "The first ray of light"),
    ("dickens", "extra", 821, "Dombey and Son", "Dombey sat in the corner"),
    ("dickens", "extra", 963, "Little Dorrit", "Thirty years ago, Marseilles"),
    ("dickens", "extra", 883, "Our Mutual Friend", "In these times of ours"),
    ("austen", "extra", 946, "Lady Susan", "MY DEAR BROTHER"),
    ("austen", "extra", 1212, "Love and Freindship", "How often, in answer"),
    ("doyle", "extra", 13152, "The Firm of Girdlestone", "The approach to the offices"),
    ("doyle", "extra", 5148, "Rodney Stone", "ON this, the first of January"),
    ("doyle", "extra", 12555, "The Tragedy of the Korosko", "The public may possibly wonder"),
    ("doyle", "extra", 5260, "A Duet, with an Occasional Chorus", "THESE are the beginnings"),
    # Step 12: fresh test books, chosen before any model saw them.
    ("dickens", "fresh", 967, "Nicholas Nickleby", "There once lived, in a sequestered"),
    ("dickens", "fresh", 700, "The Old Curiosity Shop", "Although I am an old man"),
    ("dickens", "fresh", 917, "Barnaby Rudge", "In the year 1775, there stood"),
    ("dickens", "fresh", 968, "Martin Chuzzlewit", "As no lady or gentleman"),
    ("dickens", "fresh", 564, "The Mystery of Edwin Drood", "An ancient English Cathedral"),
    ("dickens", "fresh", 46, "A Christmas Carol", "MARLEY was dead"),
    ("dickens", "fresh", 653, "The Chimes", "There are not many people"),
    ("dickens", "fresh", 678, "The Cricket on the Hearth", "The kettle began it!"),
    ("dickens", "fresh", 676, "The Battle of Life", "ONCE upon a time, it matters"),
    ("dickens", "fresh", 644, "The Haunted Man", "Everybody said so."),
    ("doyle", "fresh", 9504, "Micah Clarke", "It may be, my dear grandchildren"),
    ("doyle", "fresh", 11413, "The Refugees", "It was the sort of window"),
    ("doyle", "fresh", 10581, "Uncle Bernac", "I dare say that I had already"),
    ("doyle", "fresh", 7964, "The Mystery of Cloomber", "I, John Fothergill West"),
    ("doyle", "fresh", 8394, "The Doings of Raffles Haw", "“I'm afraid that he won't come"),
    ("doyle", "fresh", 356, "Beyond the City", "\"If you please, mum,\""),
    ("doyle", "fresh", 355, "The Parasite", "March 24."),
    ("doyle", "fresh", 11656, "The Great Shadow", "It is strange to me, Jock Calder"),
    ("doyle", "fresh", 423, "Round the Red Lamp", "My first interview with Dr. James"),
    ("doyle", "fresh", 294, "The Captain of the Polestar", "September 11th.--Lat."),
]

# Only the opening part of each extra book is needed, so only that is stored.
EXTRA_BOOKS = {number for _, split, number, _, _ in BOOKS if split == "extra"}
EXTRA_CHARS = 250_000

# Text after these markers is an editor's footnote or a printer's note.
END_MARKERS = {786: "FOOTNOTES", 1342: "CHISWICK PRESS", 121: "A NOTE ON THE TEXT",
               564: "APPENDIX: FRAGMENT", 9504: "\nAPPENDIX", 11413: "NOTE ON THE HUGUENOTS",
               11656: "THE CRIME OF THE BRIGADIER.", 8394: "End of Project Gutenberg"}

# These books put each chapter title in its own paragraph.
SEPARATE_TITLES = {139, 1023, 967, 968, 11413, 10581, 11656}

# Fresh test books are stored as excerpts spread evenly over the whole book.
FRESH_BOOKS = {number for _, split, number, _, _ in BOOKS if split == "fresh"}
FRESH_EXCERPTS = 10
EXCERPT_CHARS = 8_000
# Stories left out of a collection: the first was reused in The Mystery of
# Cloomber, and the second imitates other writers, Dickens among them.
SKIPPED_PARTS = {294: [("THE MAN FROM ARCHANGEL.", "THAT LITTLE SQUARE BOX."),
                       ("CYPRIAN OVERBECK WELLS--", "JOHN BARRINGTON COWLES.")]}


def excerpts(text, count=FRESH_EXCERPTS, size=EXCERPT_CHARS):
    """Cut `count` evenly spaced excerpts and separate them with blank lines."""
    stride = len(text) // count
    if stride < size:
        raise ValueError("The book is too short for this many excerpts")
    return "\n\n".join(text[i * stride:i * stride + size].strip() for i in range(count)) + "\n"


def book_path(author, split, title):
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return CORPUS_DIR / split / author / f"{slug}.txt"


def load_books(split):
    """Return {author: [(title, text), ...]} for one split."""
    books = {author: [] for author in AUTHORS}
    for author, book_split, _, title, _ in BOOKS:
        if book_split == split:
            text = book_path(author, split, title).read_text(encoding="utf-8")
            books[author].append((title, text))
    return books


def strip_boilerplate(raw):
    """Keep only the text between the Project Gutenberg start and end lines."""
    match = re.search(r"\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF", raw, re.S)
    if not match:
        raise ValueError("Project Gutenberg start or end line not found")
    return match.group(1).strip()


def normalize(text):
    """Give quotes, dashes, and spacing one common form.

    Editions differ in these details for reasons that have nothing to do
    with the author. The same function is used on passages given to the CLI.
    """
    # Some editions put speech in single quotes and others in double
    # quotes, so every quote mark becomes the same character.
    text = re.sub(r"[\"“”„‘’‚`´]", "'", text)
    text = re.sub(r"'{2,}", "'", text)
    # Every kind of dash becomes "--" with no spaces around it.
    text = re.sub(r"\s*(?:[—–―]|-{2,})\s*", "--", text)
    text = text.replace("…", "...")
    text = re.sub(r"\.(?: ?\.){2,}", "...", text)
    text = text.replace("æ", "ae").replace("œ", "oe").replace("Æ", "Ae").replace("Œ", "Oe")
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    # Remove italic markers and other leftover markup.
    text = re.sub(r"[_*\[\]{}|<>]", "", text)
    return " ".join(text.split())


def is_heading(paragraph):
    """True for chapter titles, part numbers, and 'The End' lines."""
    plain = paragraph.replace("_", "").strip()
    if len(plain) > 300:
        return False
    if re.match(r"(?i)(chapter|volume|book the)\s+([ivxlc]+|\d+|first|second|third|last)\b", plain):
        return True
    if re.match(r"[IVXL]+\.(\s|$)", plain) and len(plain) < 80:
        return True
    if re.fullmatch(r"(?i)(finis|the end)\.?", plain):
        return True
    letters = [c for c in plain if c.isalpha()]
    return len(letters) > 3 and all(c.isupper() for c in letters) and len(plain) < 100


def clean_book(raw, number, first_words):
    """Turn a downloaded Gutenberg file into one clean paragraph per line."""
    body = strip_boilerplate(raw.replace("\r\n", "\n"))
    body = body[body.index(first_words):]
    if number in END_MARKERS:
        body = body[:body.rindex(END_MARKERS[number])]

    # Illustration captions, which may contain another bracket pair.
    body = re.sub(r"\[(?:Illustration|Picture)(?:[^\[\]]|\[[^\]]*\])*\]", "", body)
    if number == 121:
        # A footnote and the marker that points to it.
        body = re.sub(r"\n\s*\[\d+\][^\n]*", "", body)
        body = re.sub(r"\[\d+\]", "", body)
    if number in EXTRA_BOOKS:
        body = re.sub(r"\n\s*\[(?:\d+|\*)[^\]]*\][^\n]*(?:\n[^\n]+)*", "", body)
        body = re.sub(r"\[\d+\]", "", body)
    if number in FRESH_BOOKS:
        for start, end in SKIPPED_PARTS.get(number, []):
            body = body[:body.index(start)] + body[body.index(end):]
        body = re.sub(r"\[Footnote[^\]]*\]|\[\d+\]|\{(?:\?|sic)\}", "", body)
        body = re.sub(r"\(Note [A-L]\W*Appendix\.?\)", "", body)
        body = re.sub(r"</?i>", "", body)
    if number == 9504:
        body = re.sub(r"\n(?:\(1\)|1\.) [^\n]*(?:\n[^\n]+)*", "", body)
        body = body.replace("(1)", "")
    # Layout markup found in one edition.
    body = re.sub(r"/\*\s*(?:NIND|RIGHT)?|\*/", "", body)

    paragraphs = []
    skip_title = False
    for block in re.split(r"\n\s*\n", body):
        paragraph = " ".join(block.split())
        if not paragraph:
            continue
        if skip_title:
            skip_title = False
            continue
        if number in EXTRA_BOOKS and len(paragraph) < 150 and re.match(
                r"(LETTER\b|[IVXL]+$|Book the )", paragraph):
            continue
        heading = is_heading(paragraph)
        if number in FRESH_BOOKS and len(paragraph) < 150 and re.match(
                r"(CHAPTER [A-Z-]+$|Chapter the Last$|STAVE [IVX]+|Part the \w+$|[IVXL]+$)", paragraph):
            heading = True
        if heading:
            skip_title = number in SEPARATE_TITLES and paragraph.startswith("CHAPTER")
            continue
        # One heading is glued to the paragraph after it.
        paragraph = re.sub(r"^CHAPTER [IVXL]+\. [A-Z ,'’\-]+\. ", "", paragraph)
        cleaned = normalize(paragraph)
        if any(c.isalpha() for c in cleaned):
            paragraphs.append(cleaned)
    text = "\n".join(paragraphs) + "\n"
    if number in EXTRA_BOOKS and len(text) > EXTRA_CHARS:
        text = text[:text.rindex("\n", 0, EXTRA_CHARS) + 1]
    if number in FRESH_BOOKS:
        return excerpts(text)
    return text


def download(number):
    url = f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8-sig")


def main():
    for author, split, number, title, first_words in BOOKS:
        path = book_path(author, split, title)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = clean_book(download(number), number, first_words)
        path.write_text(text, encoding="utf-8")
        print(f"{split:5}  {author:8}  {len(text):>9,} characters  {title}")
        time.sleep(1)


if __name__ == "__main__":
    main()
