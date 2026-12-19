# Verax: a tiny AI that keeps its facts outside its head

**Author:** meenos-svg (https://github.com/meenos-svg)
**Date:** 18 December 2026 (draft 1)
**Code:** this repository. Every commit is timestamped by GitHub; `LOG.md` is the running record of what was tried and what it showed.
**License:** Apache 2.0, see `LICENSE` and `NOTICE`.

*A living bank of knowledge. Don't outsmart it, outfact it.*

## How this was made

I have no machine-learning background. I built Verax from my own intuition, thinking in pictures (cells, eyes, hands, shelves) and testing each idea at tiny size before the next one. Everything was trained on my phone (a OnePlus 15, 16 GB, NumPy in Termux, and later inside my own Android app) in short runs of about 12 minutes, with rests so the phone doesn't overheat. No GPU and no ML libraries. The model, its backprop and its optimizer are written by hand in NumPy.

The code was written with Claude (Anthropic) as an AI coding assistant, and Gemma on the phone helps as a teacher. I came up with the ideas, the design, the names and the direction, and I decided what to test and what to keep. Claude turned those into code and ran the tests I asked for.

I'm not claiming any single part is new. Retrieval, tool use, pointer heads, growing a network and replay all exist in research. What I'm putting my name on is how they are put together, and the rules that hold them together. The README has a glossary that maps my names to the usual ML terms.

## The idea in one paragraph

Most language models keep their facts inside their weights, so they make facts up when they don't know. Verax splits the job. A tiny model (the **runner**, about 96,000 numbers) learns only *how to ask*: which word in the question is the thing, which kind of fact is wanted, and how to say the answer. The facts live outside it in a **bank** on storage. Plain code (the **hands**) looks the fact up and lays it in front of the runner. The runner is then only allowed to write numbers and units that are on that card. Adding a fact means adding a card, not training.

## The parts

**The runner.** A tiny decoder-only transformer. Three **cells** run twice in a ring (shared weights):
- **Adam** looks by place (where words are).
- **Eve** looks by kind (what words are).
- **Keeper** may only look at the **drawer**, the slot where the fetched card sits.

A **pointing eye** picks a word in the question instead of writing it. So the runner never needs to know thing-words at all. It knows about 147 words in total.

**The bank.** Facts filed in **zones** (topics), **shelves** (one thing each) and **cards** (one fact each). The index is an exact word-to-shelf table, not a vector search. One question loads at most two shelves.

**The hands.** Plain code, no model. They mark every question word that has a shelf as `#` before the runner reads it. When the runner writes `look @2 depth`, they fetch the card. They also enforce rules at answer time: no number or unit that isn't on the card, no empty turn, and after "look" it must point at a word. If the runner makes no sense, the hands say so ("i lost my way") instead of letting it guess.

**Saying "i do not know that".** If the question names no card the bank has, the trained answer is "i do not know that". Not knowing is a correct answer, and it is scored as one.

**Growing without starting over.** When the runner misses questions in use, they go to a **miss log**. I label each one once (`teach`), and the thing's name is cut out so it becomes a template for any thing. The next dose adds one new cell whose output starts at exactly zero, plus rows for any new words. On the day of growth nothing it says changes. Then it trains the new parts while half of every batch replays the old jobs.

**The heart.** A slow background pulse. It checks a few fresh questions, files what it gets wrong in its own miss bank, and re-reads those until it gets each one right twice in a row. When the bank is nearly empty it rests. The goal: only spend phone power where learning is needed.

**The OK pile.** A bigger model (Gemma, on the phone) acts as a teacher. It writes new wordings, checks answers against the cards, and suggests new facts. But any fact it suggests goes to an unchecked pile that a person must OK before it is filed or trained on. The teacher can help the runner learn to ask. It can't put facts in the bank on its own.

**Team mode (in my app).** A borrowed talker (Gemma) does the open conversation. Verax's bank gives it checked facts word for word, with the rule "never change, round or argue with them". A footer shows which facts came from the bank and which the bank didn't know. **Mood dials** (energy, confidence, curiosity, warmth) change how it talks, never what the facts are.

## Results so far

All numbers are from my own runs. Most are from 3 separate starts (different random seeds) so one lucky run can't fool me.

**Asking for facts (tiny-mark, 16 Dec 2026).** 3 starts, 12,000 steps each, on a PC. Tested on a fresh bank of things the runner never saw in training:
- 1-fact and 2-fact questions: 98-100%, with and without junk words.
- Question shapes it was never trained on (including clipped ones like "girders how deep"): 98-100%.
- Questions that name no card: "i do not know that" 100%.
- Wrong facts: 2 in about 1,000. Both were comparing close numbers (47 vs 48).

**First run on the phone (16 Dec).** One dose of about 11 minutes per start (about 2,200 steps, not 12,000): 1-fact 100%, 2-fact 98-99%, never-trained shapes 94-100%, wrong facts 1-2%.

**Growing (16 Dec).** Adding a silent cell changed 0 of 786 old answers (the biggest score change was 0.000002). Taught a new kind of fact (height) from 4 labelled misses: 100% on taught wordings, 63-100% on 6 never-taught wordings, 0 wrong facts. Old skills stayed at 98-100% with replay. Without replay, every old answer broke even with all old weights frozen. **Replay is what protects old skills, not freezing.** On the phone the same growth worked in one 9.4-minute dose.

**Self-play (17 Dec, in the app).** On new wordings: 261/300 right with 15 wrong facts before, 300/300 with 0 wrong after.

**Heart (17 Dec, on a PC).** New wordings went from 94.6% to 99.5% with old skills kept, and it rested two thirds of the time.

**Borrowed small talkers plus Verax's facts (17 Dec, PC).** Four small open models (135M to 600M) answered 44 fact questions, 3 runs each. Alone, they got 21-57 of 108 right and stated 33-56 wrong values. With Verax's bank behind them: 96-108 right and 0-3 wrong values. **The bank turns a small talker that makes things up into one that mostly doesn't.**

## Update, 19 December 2026: Verax merges itself (grow, then fold, many times)

**What I wanted.** Every time Verax learns new words it grows a new cell, and every cell makes training slower. Merging folds the extra cells back into a few fresh ones that relearn everything (old jobs plus every lesson) while the old brain stays in use, and the small one only takes over once it scores as well. Until now I did that by hand. I wanted it to happen by itself, over and over, without losing what it already knew.

**How it decides (my rules).** It uses the same things I was already reading in the training reports:
- *When:* 3 or more cells have grown since the last merge (or it is at the 8-child limit), the newest lessons have had time to sink in, and every old job and the lessons score 90% or more, so the bar the merge has to beat is a fair one. Speed is logged but not used, because on the phone it swings 10 to 27 steps/s with power modes while the brain stays the same.
- *How small:* the first merge goes to 6 cells. Each merge that takes over tries one cell fewer next time. A size that fails is never tried again, so it goes back up one. It shrinks until the check fails, keeps the last size that passed, and grows again by itself when what it knows outgrows that size.
- *Keep or throw away:* the same score check as before after every merge dose. A merge is thrown away after 4 checks, or when it has made no new best in 2 checks in a row (skills taking turns slipping, which is what my by-hand 4-cell merge did: 98.2, 97.9, 97.4).
- *Safety:* the old brain is never touched during a merge and is kept as a backup. Wrong facts may not go up at all. A by-hand switch back wins (it waits for the next growth), and there is an off switch.

**Results (off the phone, the app's own code on a PC).** Each round taught 3 new kinds of fact, each with 2 or 3 new words, so each growth got a cell. A copy that never merges was run on the same lessons for comparison. One seed each, so this is a first look, not proof.

*Light load* (9 new lessons a round, 8 rounds, 72 lessons in the end):
- 6 merges, all took over: 9 to 6 cells, then 10 to 5, then 8 to 4, then 7 to 4 three times. 4 cells is the floor, and it held there.
- Old jobs: 99.4-99.9% the whole way, the same as the copy that never merged (99.4-99.7%).
- Every round's lessons, round 1's included, stayed at 100%. Wrong facts: 0 in every check.
- Size: about 216,000 numbers before the first merge; about 127,000-133,000 after the later ones, against about 267,000 for the never-merge copy.

*Heavy load* (39 new lessons a round, 6 rounds, 234 lessons in the end):
- The first merge, 9 to 6 cells, slid 98.1, 97.8, 97.3 against a bar of 98.6, and was thrown away by the "no new best in 2 checks" rule. The old brain went on untouched.
- The next tries went to 7 cells and took over (11 to 7, twice). So the size search settled at 7 cells for this load, against 4 for the light one. **The right size depends on how much it knows, and it found that size by itself.**
- Old jobs 99.5-99.7% and every round's lessons 100%, the same as the copy that never merged. Wrong facts: 0.

![Light load: old skills, cells and speed over 8 rounds](img/merge-rounds-light.png)

![Heavy load: old skills, cells and speed over 6 rounds](img/merge-rounds-heavy.png)

*Speed* (engine only, same PC, 2 threads): 4 cells 28.5 steps/s, 7 cells 17.5, 11 cells 10.9. So a brain merged to 4 cells trains about 2.6 times as fast as one left at 11, and 7 cells about 1.6 times.

**Where this comes from (prior art I found afterwards).** I came to these ideas on my own, without an ML background, and only searched for related work after building them. The pieces exist:
- Growing new capacity without changing old answers: Net2Net (Chen, Goodfellow and Shlens, 2015).
- Folding a big network into a smaller one that relearns what it did: knowledge distillation (Hinton, Vinyals and Dean, 2015) and Born-Again Networks (Furlanello et al., 2018).
- Grow, then compress, then repeat, for learning task after task: Progress & Compress (Schwarz et al., DeepMind, 2018) and Compacting, Picking and Growing / CPG (Hung et al., NeurIPS 2019). These are the closest to this loop.
- Skipping problems the model is already sure of: Selective Backprop (Jiang et al., 2019).

What I think is new here is the combination at this tiny size on a phone (facts kept outside the model in a bank, so a merge can never change a fact), rules for when and how small to merge that come from the same numbers in the training report, a size search that settles by itself, and measuring how well old skills hold over many grow-and-merge rounds on one small brain. I couldn't find anyone who reported that last measurement.

**Limits.** The lessons in these runs are made-up templates, easier than real questions. One seed per load. On the phone a check comes after a whole dose (tens of thousands of steps), while here it came every 3,000 steps, so the phone gives a merge more time to catch up. The merge rules are in my app (field-brain PR 142) and have not yet run on the phone.

## Limits (honest list)

- **The runner is not a conversation model.** It asks for facts and states them. Small talk is a few memorised replies.
- **Exact look-up.** A typo or a synonym finds nothing. A thing that isn't filed can't be recognised as a thing.
- **New kinds of fact need a little training.** New things and new zones need none.
- **Comparing close numbers** is its weakest skill.
- **Tiny scale.** About 100,000 numbers, 3 starts, mostly templated questions. Nothing here shows it holds up at real size or on messy real-world questions.
- **Many results were on a PC first.** Several app features (team mode, heart, science zone) are built and tested off the phone but not yet proven on it.
- **The talker is borrowed for now.** Open conversation comes from Gemma. I'm working on a from-scratch talker of my own.
- **A person is in the loop on purpose.** The OK pile is slow, and that is the point.

## Timeline

- **14-15 Dec 2026:** first experiments on the phone. Skills plus a router; growing new aisles without forgetting; Adam and Eve (place and kind); the tower with an outside archive; the bank of zones, shelves and cards; word-level asking.
- **15-16 Dec:** tiny-talk, then tiny-mark (the hands mark shelf words). First phone runs, 3 starts.
- **16 Dec:** tiny-grow-runner (miss log, lessons, silent growth, freeze, replay). First growth on the phone. Moods and people memory in the app.
- **17 Dec:** self-play, the heart, team mode, math and code hands, the science zone, borrowed small talker test. Public name chosen: Verax ("truthful").
- **18 Dec:** this write-up, Apache 2.0 license, credits list.
- **19 Dec:** merging by itself: when, how small, keep or throw away; tested over many rounds.

## What's next

- A from-scratch talker of my own, so Verax doesn't need a borrowed one.
- A "doubt checker" that flags when sources disagree, values are out of range, or facts break rules between them.
- Better comparing of close numbers.
- More starts and real (not templated) questions.
- A PC version later, kept alongside the phone version.
