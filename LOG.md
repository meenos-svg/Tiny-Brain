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

## 2026-12-16: tiny-grow-runner (the runner matures without a restart)

**Change:** a new file on top of tiny-mark. It copies a trained tiny-mark brain and lets it grow in doses:
- **Miss log.** In chat, every "i do not know that" or lost turn is written to a file. Typing "wrong" logs the last answer too.
- **Lessons.** `teach` asks which card each miss wanted. "how tall are the joists" + height becomes `how tall are the {t}s => height`, for any thing.
- **Growth.** New words get new rows, with scores starting at -5 so they are never picked yet. One new cell (a child) joins the ring with its gain at 0, so it is there but silent.
- **Dose.** Half of each batch is the lessons, half is the old jobs again (replay). With freeze on, only the child and the new word rows can move: 19,459 of 115,129 numbers.

**Test:** 3 tiny-mark starts trained to 12,000 steps, then grown and trained 1,500 steps on 4 pretend misses about a card kind it never had (height): "how tall are the {t}s", "how tall is each {t}", "what is the {t} height", "height of the {t}s". Run on Claude's machine, about 3.5 min per run on one core.

Before growth, the old runner missed all 100 height questions on every start. It said "i do not know that" to 100, 100 and 50 of them. It stated no wrong facts.

At growth, before any training, on all 12 runs: 0 of 786 old answers changed, the biggest score change was 0.000002, and no new word was ever the top pick.

| After 1,500 steps (starts 1 / 2 / 3) | A: grow + freeze + replay | B: grow, no freeze, replay | C: grow + freeze, NO replay | D: no new cell, no freeze, replay |
|---|---|---|---|---|
| old answers changed (of 786) | 8 / 1 / 0 | 5 / 4 / 2 | 786 / 786 / 786 | 6 / 6 / 2 |
| old 1 fetch | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| old 2 fetch (was 99 / 99 / 99) | 98 / 98 / 99 | 100 / 98 / 100 | 0 / 0 / 0 | 99 / 98 / 100 |
| old wrong facts (was about 1%) | 1.1 / 1.1 / 0.6 | 0.8 / 1.0 / 0.6 | 0 | 1.0 / 1.3 / 0.6 |
| height, taught shapes (plain and junk) | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| height, 6 never-taught shapes | 83 / 63 / 83 | 100 / 91 / 79 | 100 / 100 / 100 | 100 / 100 / 83 |
| height wrong facts | 0 | 0 | 0 | 0 |

**What it showed:**
- Growth is an exact no-op on the day it happens.
- Replay is what keeps old skills. Freezing alone does not. In C every old number was locked, and the child still took over the shared line, so every old question got a height-style answer. That is the difference from tiny-grow's aisles, where a router kept the new aisle out of old jobs.
- Freezing did not hurt old skills, but it learned the never-taught shapes a bit worse (63-83% against 79-100% unfrozen).
- For height, the new cell was not needed. D, which only added the two words, did as well as A and B. Height is close to depth and width (same card sentence, same answer form), so it is a small step.

**What this does not show:**
- Not run on the phone. 1,500 steps is probably about one 12-minute dose there, going by the tiny-mark estimate.
- One kind of new skill, and an easy one. A skill unlike the old ones (new answer form, two-thing questions) was not tested, and that is where a new cell should matter.
- Lessons are 1-fetch only. `teach` refuses two-thing questions.
- A second growth on top of the first was not tested.
- Only 1,500 steps, so whether the frozen version catches up on new shapes with more steps is unknown.
- The miss log can only catch "i do not know" or lost turns on its own. A confident wrong answer needs you to type "wrong".

**Open next:** a gate so the child only speaks when a lesson word is in the question (like tiny-grow's router); a skill unlike the old ones; a second growth.

## 18 Dec 2026: Verax talker, first small-scale check (CPU, no GPU)

Code is in `talker/`. These were wiring checks on a 4-core CPU before the first Kaggle run. They don't tell us how good the talker will be.

**Setup:** a 1M-parameter talker (old micro shape), trained for 20 minutes (about 3,000 steps of 32 × 256 tokens). Stories were 19,000 scripted ones, not TinyStories, because Hugging Face is blocked here. There were 30,000 team chats and 3,000 fake teacher chats. The test used 300 chats about 39 things it never saw.

| test | result |
|---|---|
| asked tiny for the right thing and kind | 29 / 252 |
| copied tiny's value exactly | 24 / 223 |
| no ask when none was needed (small talk) | 48 / 48 |
| replies with a made-up number | 1 / 300 |
| llama.cpp GGUF gives the same greedy reply as PyTorch | yes, on the 3 prompts tried |
| growth 1.9M → 4.2M → 17M changes the answers | no (largest log-odds change about 4e-6) |

**What it showed:**
- The format works end to end, from training through the pretend-tiny loop to the GGUF.
- It picks the right kind most of the time but often garbles new thing names (it gave "jordan" for japan and "dolinmi" for dolphin). Copying an unseen name is the hard part at this size and time. A first run without made-up names got 0 / 249, so adding them helped.
- With no teacher chats, it asks tiny about everything, even "what should I cook". The scripted chats are mostly fact questions.

**What this does not show:**
- Anything about English quality on real TinyStories, or the 17M size.
- The teacher path with a real teacher model. It was checked only on hand-written teacher outputs.
- Phone speed.

## 18 Dec 2026: first Kaggle runs (pure: TinyStories + scripted team chats, no teacher)

| test (500 chats, things never seen) | micro 1.9M, 20 min | base 17M, 4 h |
|---|---|---|
| asked tiny for the right thing | 108 / 411 | 246 / 411 |
| copied tiny's value exactly | 93 / 365 | 215 / 365 |
| no ask when none was needed | 89 / 89 | 89 / 89 |
| replies with a made-up number | 2 / 500 | 27 / 500 |

**What it showed:**
- English: after 4 hours the story starts are fluent and on topic.
- When the ask was right, the value was copied exactly, even long ones like "142,008 kilograms", and two facts in one reply worked.
- Size helped copying names: japan, mongolia, limestone and ceramic were garbled at 1.9M and right at 17M. Rare names were still garbled ("yangtabel", "terracormar").
- The made-up numbers came from the practice chats: every two-fact chat had both values known, so when tiny said "unknown" for one, the talker still wrote two numbers ("terracotta ... 7.10 lb/ft3").
- It sometimes swapped the thing in its sentence ("Sure. Shark has a color of brown"), mostly in the capitalized answer form.
- With no teacher it still asks tiny about non-fact questions ("what should i cook" -> [tiny: cook diet]).

**Fixes (PR 6):** two-fact practice chats where either fact can be unknown; practice names from real, rarer story words instead of syllables; and hands (`hands.py`): a number guard (digits only from tiny or the user) and a name snap (an unknown ask is snapped to the one filed thing in the message). The test now reports the talker alone and with hands. The test set changed too (it now has two-fact chats with unknowns), so new scores are not exactly comparable to the table above.

Check on CPU with the old 1M talker (200 test chats, new test set): talker alone got 15/164 right asks and 0/200 made-up numbers. With hands it got 114/164 right asks, 112/142 exact copies and 0/200 made-up numbers. Most of that gain is the name snap doing tiny's lookup. The talker still has to get the kind right and write the reply.

## 18 Dec 2026: base run with the fixes (17M, 4 h, pure, PR 7 data)

| test (500 chats) | talker alone | with hands |
|---|---|---|
| asked tiny for the right thing | 350 / 417 | 360 / 417 |
| copied tiny's value exactly | 309 / 369 | 323 / 369 |
| no ask when none was needed | 83 / 83 | 83 / 83 |
| replies with a made-up number | 0 / 500 | 0 / 500 |

**What it showed:** made-up numbers went from 27 to 0 even without hands, so the cause really was the practice chats. Two-fact replies with one unknown now come out right. Most rare names are copied correctly now.

**Still wrong:** a few words (rhino, amazon) send the ask off the rails ("[tiny: Sure. The diet of Sure…"), so the ask never closes. Sometimes the value is right but the name in the sentence is wrong ("Sure. Crocodo has a height of 70517 feet"). With no teacher it still asks tiny about non-fact questions ("what should i cook" -> [tiny: tonight speed]).

**Next (PR 8):** an ask guard in the hands (letters only, at most five words, close only after a known kind). On the old 1M talker it changed nothing (114/164 with or without it), because that talker's misses are wrong kinds, not broken asks. It has not been tried on the 17M talker yet.
