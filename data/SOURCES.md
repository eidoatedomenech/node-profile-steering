# Sources

Both texts are public domain, from Project Gutenberg, and are first-person prose by the
author about their own experience. Project Gutenberg's header, footer and licence are
left in the files and stripped at read time by `clean_text()` in `src/profiles.py`.

| file | work | author | PG |
|---|---|---|---|
| `twain_death_of_jean.txt` | *Mark Twain's Letters — Volume 6 (1907-1910)*, the span containing "The Death of Jean" | Mark Twain | [3198](https://www.gutenberg.org/ebooks/3198) |
| `martineau_sick_room.txt` | *Life in the Sick-Room: Essays by an Invalid*, 2nd ed. (1844) | Harriet Martineau | [74254](https://www.gutenberg.org/ebooks/74254) |

After cleaning: Twain 11,940 words / 561 sentences, Martineau 48,269 words / 1,393
sentences. The sha256 of each file is recorded in `results/run1/profiles.json`.

The Martineau file opens and closes on the publisher's book catalogue, which is 40 of its
1,393 sentences. Removing them moves her profile by 0.0082 — about a third of the
instrument's own noise, and it widens the gap between the two authors from 0.3166 to
0.3224. Measured in `results/run1/front_matter_check.json`.
