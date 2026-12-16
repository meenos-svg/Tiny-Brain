# Field Brain: running log

## 2026-12-16: tiny-mark (the hands mark shelf words)

**Change from tiny-talk:** before the runner reads a question, the hands check each word against the index. A word with a shelf shows as "#". Any other unknown word shows as "?". Nothing else changed. The runner has 95,670 numbers and 147 words (one new word, "#").

**Why:** the misses in tiny-talk and tiny-eyes came from junk words and thing-words both showing as "?". In training, junk sits at the edges of a question, so some starts learned to skip a "?" at the front. That broke "girders how deep". More eyes can't separate two words that look identical to the runner.

**Test:** 3 starts at 12,000 steps each, run on Claude's machine (not on the phone), about 31 minutes per start.

| Whole questions (fresh bank, never-trained things) | Start 1 | Start 2 | Start 3 |
|---|---|---|---|
| 1 fetch, plain / junk | 100 / 100 | 100 / 99 | 100 / 100 |
| new: thing first | 100 | 100 | 100 |
| new: new join | 100 | 100 | 100 |
| new: tell me how | 100 | 100 | 100 |
| new: clipped ("girders how deep") | 100 | 100 | 100 |
| 2 fetch, plain / junk | 100 / 100 | 100 / 100 | 98 / 100 |
| new: things first / tell me which | 100 / 100 | 100 / 98 | 100 / 100 |
| missing card said correctly | 100 | 100 | 100 |
| names no card (trained / new) | 100 / 100 | 100 / 100 | 100 / 100 |
| small talk new wordings | 60 | 60 | 80 |

For comparison, tiny-talk (from the earlier chat) had one start at 0% on the clipped shape. tiny-eyes had misses of 32-84% on three never-trained rows.

**The only wrong facts (2 questions out of about 1,000):** in both, the runner pointed at the right words and fetched the right cards. It then judged close counts wrongly (47 vs 48, 39 vs 42). That is a comparison weakness, not a pointing one.

**What this does not show:**
- It has not been run on the phone.
- It covers 3 starts only.
- The runner's job is now easier. It no longer has to work out the thing from word order. If a word isn't filed, the runner can't tell it is a thing.
- Typos and synonyms still find nothing.
- Small talk is still memorised replies.
- tiny-talk was not re-run side by side here. Its numbers come from the earlier chat.

**Open next:** comparing close numbers; a phone run; more starts.
