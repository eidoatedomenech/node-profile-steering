# The two testimonies

Both are public domain, both from Project Gutenberg, both first-person prose by the
author about their own experience. They are the files the measured run used; their
sha256 is recorded in `results/run1/profiles.json`.

| file | work | author | PG | words |
|---|---|---|---|---|
| `twain_death_of_jean.txt` | *The Death of Jean* (1909) and the surrounding letters | Mark Twain | [3198](https://www.gutenberg.org/cache/epub/3198/pg3198.txt) | ~11,000 |
| `martineau_sick_room.txt` | *Life in the Sick-Room: Essays by an Invalid*, 2nd ed. (1844) | Harriet Martineau | [74254](https://www.gutenberg.org/cache/epub/74254/pg74254.txt) | ~40,000 |

The Twain file is the excerpt from the all-caps heading `THE DEATH OF JEAN` to the
end matter; the Martineau file is the full text. Project Gutenberg header and footer
are stripped at read time by `clean_text()` in `src/profiles.py`, not in the files.

## A confound this repository does not resolve

These two texts differ in author **and** in subject: a father on his daughter's
death, and a chronically ill woman on her sickroom. The experiment's claim is
therefore about two *deposited profiles* producing distinguishable output — not
about an author's identity being transmitted. Fixing that needs two texts by the
same author on different subjects, and two authors on the same subject.

## Why not their real autobiographies

Both wrote one, and using those would have matched the genre properly. Twain's is on
Project Gutenberg as clean text ([19987](https://www.gutenberg.org/cache/epub/19987/pg19987.txt));
Martineau's 1877 *Autobiography* is not, and the only full text available is an OCR
scan with visible errors in its first line (archive.org
`harrietmartineau01martuoft`). Pairing clean text against OCR would have introduced
a text-quality confound worse than the subject one, so the idea was dropped.
