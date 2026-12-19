# My ideas and their research names

**Author:** meenos-svg (https://github.com/meenos-svg)
**Started:** 19 December 2026. **Last updated:** 19 December 2026 (merging by itself, many-round test; scribe, coding split and teaser bank built; a moment of self-reflection).
**Kept up to date:** a new row is added each time a new idea gets built.

I have no machine-learning background. I built Verax by working things out in my own pictures (cells, eyes, hands, shelves, a heart) and testing each idea at tiny size on my phone. Many of those ideas turned out to already have names in AI research. This page is the running record: what I called each idea, when I built it, what it does, what researchers call it, and the key paper.

Every date can be checked. The public code and its history are in this repo. The phone app is a private repo, so for app work I give the pull request (PR) number and its merge date. The code was written with Claude (Anthropic) as an AI coding assistant. The ideas, the design, the names and the decisions about what to test and keep are mine (see `NOTICE` and `docs/verax-design.md`).

## How to read the "found it on my own" column

- **Yes**: I came to the idea from my own reasoning and built it *before* I knew it had a research name. The name came later, from the glossary (16 Dec) or the prior-art search (19 Dec).
- **Partly**: the goal was mine, but the method was worked out with Claude, or I'd already heard the general idea.
- **No**: a known method, named as such, that I chose to test. Listed so the record is complete and honest.

## Honest summary

None of these parts is new on its own. Each one below has earlier research, and I link it. What I haven't found elsewhere (from a search on 19 Dec 2026, so not proof) is:

1. **The whole set put together at phone scale.** A model of about 100,000 numbers that holds no facts, a bank of checked cards outside it, plain-code hands that enforce "numbers only from cards", growth, merging and a study "heart", all trained on a phone in 12-minute doses.
2. **Many rounds of grow, then merge, then grow again,** on a phone, while keeping old skills. Research has grow-then-compress (Progress & Compress, CPG), but I haven't seen it measured over many rounds at this scale. That is the result most worth writing up next.
3. **A person's OK as a hard gate on facts.** The teacher model can teach the tiny model *how to ask*, but it can't put a fact in the bank without me.

## The table

| # | My name for it | Built | Found it on my own? | Research name |
|---|---|---|---|---|
| 1 | Tiny's fact bank outside the brain (zones, shelves, cards) | 14-15 Dec 2026 | Yes | Retrieval-augmented models; "cognitive core" |
| 2 | Hands: numbers only from cards | 15-16 Dec | Yes | Tool use; constrained decoding; retrieval gate |
| 3 | Pointing eye, Adam and Eve | 14-16 Dec | Yes | Pointer networks; position vs content attention |
| 4 | Growing new cells (silent child cell) | 14-16 Dec | Yes | Function-preserving growth (Net2Net); progressive networks |
| 5 | Freeze and replay | 16 Dec | Partly | Rehearsal / experience replay against catastrophic forgetting |
| 6 | Merge cells | 17 Dec | Partly | Knowledge distillation; born-again networks |
| 7 | The grow-then-merge loop | 17 Dec | Yes | Progress & Compress; Compacting, Picking and Growing (CPG) |
| 8 | Nudge (skip what it already knows) | 17 Dec | Yes | Selective Backprop; loss-based example skipping |
| 9 | Miss bank and the heart | 16-17 Dec | Yes | Hard-example mining; spaced repetition; active learning |
| 10 | Self-play on real cards | 17 Dec | No | Self-generated quizzes with a checker (related to self-training, STaR) |
| 11 | Noise training (on by default since 19 Dec) | 17 Dec | No | Noise / typo data augmentation |
| 12 | Spaced repetition boxes | 17 Dec | No | Spaced repetition (Leitner boxes) |
| 13 | Focus on misses, easy first (tested 19 Dec, taken out) | 17 Dec | No | Hard-example mining; curriculum learning |
| 14 | Teacher cards wait for my OK (the OK pile) | 16 Dec | Yes | Human-in-the-loop learning |
| 15 | Team mode (Gemma talks, tiny gives facts) | 17 Dec | Partly | Retrieval-augmented generation (RAG) |
| 16 | Doubt checker | idea 17-18 Dec; first piece built 17 Dec | Yes | Truth discovery; fact verification; consistency checking |
| 17 | Verax's own talker with a fact slot | 18 Dec | Partly | From-scratch small LM + tool calls; loss masking; constrained decoding |
| 18 | The judge | 18 Dec | Partly | Verifier / reward model |
| 19 | Gemma as teacher (wordings, lessons, chats) | 16-18 Dec | Partly | Distillation by data (synthetic training data) |
| 20 | Coding team split (talker plans, coder writes, hands test) | 19 Dec 2026 | Yes | Planner/executor split; task decomposition |
| 21 | Scribe memory cell (a notebook for the plan) | 19 Dec 2026 | Yes | Scratchpad; external / working memory |
| 22 | Merge by itself (when, how small, keep or throw away) | 19 Dec | Yes (rules from my report-reading; written with Claude) | Progress & Compress; CPG; architecture/size search |
| 23 | Teaser bank (checked code samples for the coder) | 19 Dec 2026 | Yes | Retrieval-augmented code generation; skill library |
| 24 | A moment of self-reflection (the breath, and stepping back) | 19 Dec 2026 | Yes (from how I work on a job; the checks written with Claude) | Self-refinement / self-critique; verification with tools; step-back prompting |

## Each idea in plain words

### 1. Tiny's fact bank outside the brain
- **Built:** 14-15 Dec 2026 on the phone (tiny-tower, then tiny-bank). First commit here 16 Dec (`tiny-mark.py`).
- **What it does:** the tiny model learns only *how to ask*. Facts sit in a bank on storage (zones, shelves, cards). Adding a fact means adding a card, not training.
- **Research name:** retrieval-augmented language models; Karpathy's "cognitive core" (a small model that reasons and looks facts up instead of memorising them).
- **Key papers:**
  - Borgeaud et al., *Improving language models by retrieving from trillions of tokens* (RETRO), 2021. https://arxiv.org/abs/2112.04426
  - Apple, *Pretraining with hierarchical memories: separating long-tail and common knowledge*, 2025 (a 160M "anchor" model plus a fetched memory bank). https://arxiv.org/abs/2510.02375
  - Allen-Zhu and Li, *Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws*, 2024 (about 2 bits of knowledge per parameter, which is why a tiny model can't hold many facts). https://arxiv.org/abs/2404.05405
  - Karpathy, "cognitive core" post, 2025. https://x.com/karpathy/status/1938626382248149433
  - Wang et al., *KBLaM: Knowledge Base augmented Language Model*, 2024. https://arxiv.org/abs/2410.10450
- **How mine differs:** the index is an exact word-to-shelf table, not a vector search, and the model is about 100,000 numbers, small enough to train on a phone.

### 2. Hands: numbers only from cards
- **Built:** 15 Dec (tiny-talk), in this repo 16 Dec (`tiny-mark.py`). Same rule added to the talker 18 Dec (`talker/hands.py`, PR #7 and #8).
- **What it does:** plain code, not a model, fetches the card and enforces the rules. The model may not write a number or unit that isn't on the card. If it makes no sense, the hands say "i lost my way" instead of guessing.
- **Research name:** tool use (the model's `look` is a tool call); constrained decoding; a retrieval gate in code.
- **Key papers:**
  - Schick et al., *Toolformer: Language Models Can Teach Themselves to Use Tools*, 2023. https://arxiv.org/abs/2302.04761
  - Geng et al., *Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning*, 2023. https://arxiv.org/abs/2305.13971
  - Liu and Ding, *A List a Model May Read Is Not a Lookup: In-Context Tool Registries Fix Over-Refusal but Not Fabrication*, 2026. A model given the list still made things up; a gate in code stopped it. That is the same bet my hands make. https://arxiv.org/abs/2612.15508
- **Known gap (shared with that paper):** typos and synonyms find nothing.

### 3. Pointing eye, Adam and Eve
- **Built:** 14-16 Dec (tiny-pair, tiny-point, tiny-mark).
- **What it does:** the model points at a word in the question instead of writing it, so it never needs to know thing-words. Adam looks by place, Eve looks by kind.
- **Research name:** pointer networks / copy attention; position-based vs content-based attention.
- **Key papers:**
  - Vinyals et al., *Pointer Networks*, 2015. https://arxiv.org/abs/1506.03134
  - He et al., *DeBERTa: Decoding-enhanced BERT with Disentangled Attention* (separates content and position in attention), 2020. https://arxiv.org/abs/2006.03654

### 4. Growing new cells
- **Built:** first as "aisles" and "children" in early phone tests (14-15 Dec). As `tiny-grow-runner.py` on 16 Dec (this repo). In the app 16 Dec (PR 69).
- **What it does:** adds a new cell whose output starts at exactly zero, plus rows for new words. On the day it grows, nothing it says changes (0 of 786 old answers changed). Then it trains the new parts.
- **Research name:** function-preserving network growth; zero-initialised residual branches; progressive networks.
- **Key papers:**
  - Chen, Goodfellow and Shlens, *Net2Net: Accelerating Learning via Knowledge Transfer*, 2015. https://arxiv.org/abs/1511.05641
  - Rusu et al., *Progressive Neural Networks*, 2016. https://arxiv.org/abs/1606.04671
  - Bachlechner et al., *ReZero is All You Need* (a gain that starts at zero), 2020. https://arxiv.org/abs/2003.04887

### 5. Freeze and replay
- **Built:** 16 Dec (`tiny-grow-runner.py`).
- **What it does:** old weights are locked; half of every batch repeats the old jobs. My test showed replay is what protects old skills, not freezing. With freezing alone, every old answer broke.
- **Research name:** rehearsal / replay against catastrophic forgetting; frozen weights.
- **Key papers:**
  - Robins, *Catastrophic Forgetting, Rehearsal and Pseudorehearsal*, 1995. https://doi.org/10.1080/09540099550039318
  - Kirkpatrick et al., *Overcoming catastrophic forgetting in neural networks* (EWC), 2017. https://arxiv.org/abs/1612.00796

### 6. Merge cells
- **Built:** 17 Dec (app PR 87). First phone merge the same day: 14 cells down to 4, score 98.1 vs 84.2 for the old brain, about twice as fast. The old brain is kept as a backup and the swap only happens if a score gate passes.
- **What it does:** folds all the grown child cells into a fresh small runner that learns every old job and every lesson again.
- **Research name:** knowledge distillation / model compression; born-again networks (a student the same size or smaller can match or beat its teacher).
- **Key papers:**
  - Hinton, Vinyals and Dean, *Distilling the Knowledge in a Neural Network*, 2015. https://arxiv.org/abs/1503.02531
  - Furlanello et al., *Born-Again Neural Networks*, 2018. https://arxiv.org/abs/1805.04770
- **How mine differs:** my merge retrains on the tasks and lessons, not on the old model's soft outputs, so it is closer to "retrain small on everything" than to classic logit distillation.

### 7. The grow-then-merge loop
- **Built:** 17 Dec, once merging existed: the merged 4-cell runner went on to grow a 5th cell for a new lesson the same day. App PR 140 (19 Dec) merges into 6 cells; PR 142 (open) lets tiny decide when to merge.
- **What it does:** grow when something new must be learned, merge when it gets big and slow, then keep growing. Like a body that adds then consolidates.
- **Research name:** Progress & Compress; Compacting, Picking and Growing (CPG).
- **Key papers:**
  - Schwarz et al., *Progress & Compress: A scalable framework for continual learning*, 2018. Closest match to my loop. https://arxiv.org/abs/1805.06370
  - Hung et al., *Compacting, Picking and Growing for Unforgetting Continual Learning*, NeurIPS 2019. https://arxiv.org/abs/1910.06562
- **What may be new:** many rounds of this on one tiny brain, measured for forgetting each round. First measured 19 Dec (off the phone): see idea 22 and `docs/verax-design.md`.

### 8. Nudge (skip what it already knows)
- **Built:** 17 Dec (app PR 105). On a trained brain: 28 steps per CPU-second instead of 10, same scores.
- **What it does:** skips the learning step on any problem where every scored word is already easy, so the phone only works where learning is needed. (Not to be confused with my older "nudge" rules in the hands, which stop an empty turn.)
- **Research name:** Selective Backprop; loss-based example skipping.
- **Key paper:** Jiang et al., *Accelerating Deep Learning by Focusing on the Biggest Losers* (Selective Backprop), 2019. https://arxiv.org/abs/1910.00762
- **How mine differs:** Selective Backprop skips easy examples *by chance*; mine is a hard cutoff on the worst word in the answer.

### 9. Miss bank and the heart
- **Built:** miss log 16 Dec (`tiny-grow-runner.py`). Miss bank and heart 17 Dec (app PR 110). Off-phone test: new wordings 94.6% to 99.5%, old skills kept, and it rested two thirds of the time.
- **What it does:** a slow background pulse checks a few fresh questions, files what it gets wrong, and re-reads each one until it gets it right twice in a row, like re-reading a page of a book. When nothing is waiting, it rests.
- **Research name:** hard-example mining; spaced repetition; active learning.
- **Key papers:**
  - Shrivastava et al., *Training Region-based Object Detectors with Online Hard Example Mining*, 2016. https://arxiv.org/abs/1604.03540
  - Amiri et al., *Repeat before Forgetting: Spaced Repetition for Efficient and Effective Training of Neural Networks*, 2017. https://aclanthology.org/D17-1255/

### 10. Self-play on real cards
- **Built:** 17 Dec (app PR 89). On new wordings: 261/300 with 15 wrong facts before, 300/300 with 0 wrong after.
- **What it does:** every 250 steps, tiny quizzes itself on real bank cards, checks each answer against the card, and drills what it missed.
- **Research name:** the word "self-play" usually means playing against yourself (as in AlphaZero). What I built is closer to self-generated quizzes with an exact checker.
- **Key paper (related):** Zelikman et al., *STaR: Bootstrapping Reasoning With Reasoning* (keep what checks out, learn from it), 2022. https://arxiv.org/abs/2203.14465

### 11. Noise training
- **Built:** 17 Dec (app PR 90, off by default). Noisy questions 294 to 298 of 300, clean unchanged.
- **Fair test, 19 Dec:** on a ~300-lesson brain (3 seeds, same start, same steps) it lifted new wordings from 92.1% to 93.3%, messy questions from 99.6% to 100%, and wrong facts went from 11 to 9 of 240. It had no speed cost. Turned on by default (app PR 145).
- **What it does:** adds typos, swapped words and a stray "um" to a quarter of the lesson questions.
- **Research name:** noise data augmentation.
- **Key paper:** Belinkov and Bisk, *Synthetic and Natural Noise Both Break Neural Machine Translation*, 2017. https://arxiv.org/abs/1711.02173

### 12. Spaced repetition boxes
- **Built:** 17 Dec (app PR 91). Old jobs 95.3% to 97.5%.
- **What it does:** each lesson and old job sits in a box from 1 to 4. Known ones are reviewed less often.
- **Research name:** spaced repetition (Leitner system).
- **Key paper:** Settles and Meeder, *A Trainable Spaced Repetition Model for Language Learning*, 2016. https://aclanthology.org/P16-1174/

### 13. Focus on misses, easy first
- **Built:** 17 Dec (app PR 88, off by default). Honest result: no gain at this size.
- **Fair test, 19 Dec:** on a ~300-lesson brain (3 seeds, scored from 25 to 3,000 steps), neither learned new lessons faster or scored higher than the defaults (self-play, spaced repetition, nudge). Both were taken out of the app (app PR 145). A likely reason: the nudge and spaced repetition already spend the effort where the misses are.
- **Research name:** hard-example mining; curriculum learning.
- **Key paper:** Bengio et al., *Curriculum Learning*, ICML 2009. https://doi.org/10.1145/1553374.1553380

### 14. Teacher cards wait for my OK (the OK pile)
- **Built:** 16 Dec (app PR 72), after the teacher filed two wrong building facts on its own. My rule: facts must be factual.
- **What it does:** any fact a bigger model suggests goes to an unchecked pile. Nothing is filed or trained on until I OK it. Cards keep their source, like a citation.
- **Research name:** human-in-the-loop machine learning.
- **Key paper:** Wu et al., *A Survey of Human-in-the-loop for Machine Learning*, 2021. https://arxiv.org/abs/2108.00941

### 15. Team mode (Gemma talks, tiny gives facts)
- **Built:** 17 Dec (app PR 99). In a test of four small borrowed talkers (135M to 600M), they stated 33-56 wrong values alone and 0-3 with tiny's bank behind them.
- **What it does:** a borrowed talker does the conversation; tiny's bank gives it checked facts word for word, and a footer shows which facts came from the bank.
- **Research name:** retrieval-augmented generation (RAG).
- **Key paper:** Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, 2020. https://arxiv.org/abs/2005.11401

### 16. Doubt checker
- **Built:** idea 17-18 Dec. The first piece, flagging cards where two sources disagree ("source clashes"), was built 17 Dec in the science zone (app PR 111). Rules between facts and out-of-range values are not built yet.
- **What it does (goal):** call BS the way I do on a job: check new facts against basic rules and against each other, and flag clashes for me.
- **Research name:** truth discovery (deciding which source to trust when they disagree); fact verification; consistency checking.
- **Key papers:**
  - Li et al., *A Survey on Truth Discovery*, 2015. https://arxiv.org/abs/1505.02463
  - Thorne et al., *FEVER: a large-scale dataset for Fact Extraction and VERification*, 2018. https://arxiv.org/abs/1803.05355

### 17. Verax's own talker with a fact slot
- **Built:** 18 Dec (this repo, `talker/`, PR #5, then #7 and #8). Trained from random weights on Kaggle's free GPU. Base run: 0 made-up numbers in 500 tries.
- **What it does:** a from-scratch talker writes `[tiny: thing kind]` and stops. Tiny's bank answers into a `<fact>` slot, and the talker copies it. The talker is never trained on what goes inside the slot, so values can only come from tiny.
- **Research name:** small language models trained from scratch; tool calls; loss masking; constrained decoding.
- **Key papers:**
  - Eldan and Li, *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*, 2023 (also the talker's English data). https://arxiv.org/abs/2305.07759
  - Schick et al., Toolformer (above). https://arxiv.org/abs/2302.04761
- **How mine differs:** masking the fact values out of the loss, so the talker can't learn facts even by accident. I haven't found that exact rule in the papers above.

### 18. The judge
- **Built:** 18 Dec (this repo, `talker/judge.py`, PR #6).
- **What it does:** a second small from-scratch model reads a finished reply and says `ok` or names the problem (changed value, made-up value, wrong thing, left out). It is compared honestly against plain rules: rules 70%, judge 73%, both together 94% on a small CPU test.
- **Research name:** verifier / reward model.
- **Key papers:**
  - Cobbe et al., *Training Verifiers to Solve Math Word Problems*, 2021. https://arxiv.org/abs/2110.14168
  - Ouyang et al., *Training language models to follow instructions with human feedback* (reward models), 2022. https://arxiv.org/abs/2203.02155

### 19. Gemma as teacher
- **Built:** 16 Dec (app PR 71: Gemma writes question wordings and lessons for tiny). 18 Dec: optional teacher-written chats for the talker (`USE_TEACHER` switch), so I can compare a "pure" run with a taught one.
- **What it does:** a bigger model writes training text. It teaches wording, never facts.
- **Research name:** distillation by data / synthetic training data.
- **Key papers:**
  - Wang et al., *Self-Instruct: Aligning Language Models with Self-Generated Instructions*, 2022. https://arxiv.org/abs/2212.10560
  - Eldan and Li, TinyStories (above), which trained small models on text written by a bigger one. https://arxiv.org/abs/2305.07759

### 20. Coding team split
- **Idea:** 19 Dec 2026. **Built:** 19 Dec 2026 (app PR 144), together with the scribe (21).
- **What it does:** a talker doesn't need to write code, and a coder can't be asked in plain words. That's the problem. So split the job: the talker (Gemma) turns my plain-words request into a short, exact job list, 2 to 6 steps that each name a function. A small code-only model writes one step at a time from that list. Tiny supplies the facts, and the code hands check each step. A step that fails the check goes back to the coder once with the reason, then waits for me.
- **Research name:** planner/executor split; task decomposition; decomposing a program into functions; self-debugging from feedback.
- **Key papers:**
  - Zhou et al., *Least-to-Most Prompting Enables Complex Reasoning in Large Language Models* (break a problem into smaller steps first), 2022. https://arxiv.org/abs/2205.10625
  - Wang et al., *Plan-and-Solve Prompting* (plan first, then carry out the plan), 2023. https://arxiv.org/abs/2305.04091
  - Shen et al., *HuggingGPT* (one model plans, other models do the parts), 2023. https://arxiv.org/abs/2303.17580
  - Zelikman et al., *Parsel: Algorithmic Reasoning with Language Models by Composing Decompositions* (write a program as named functions, one at a time), 2022. https://arxiv.org/abs/2212.10561
  - Chen et al., *Teaching Large Language Models to Self-Debug* (fix code from the checker's feedback), 2023. https://arxiv.org/abs/2304.05128

### 21. Scribe memory cell
- **Idea:** 19 Dec 2026. **Built:** 19 Dec 2026 (app PR 144).
- **What it does:** a scribe keeps a notebook for one coding task and keeps the ball rolling: it decides who acts next and hands each step out. The notebook is grouped by team member: the goal and plan (talker), one line per part written so far (coder), facts (tiny), check results (hands), and my notes. The coder only ever sees the goal, those one-line notes, the facts, my notes and its one step. It never sees the whole chat or the earlier code, so its prompt stays the same size however long the job gets. I can read, edit and clear the notebook in the chat.
- **Research name:** scratchpad; external / working memory.
- **Key papers:**
  - Nye et al., *Show Your Work: Scratchpads for Intermediate Computation with Language Models*, 2021. https://arxiv.org/abs/2112.00114
  - Graves, Wayne and Danihelka, *Neural Turing Machines* (a network with memory it can read and write), 2014. https://arxiv.org/abs/1410.5401
  - Packer et al., *MemGPT: Towards LLMs as Operating Systems* (a model that keeps its own notes outside its context), 2023. https://arxiv.org/abs/2310.08560
- **Result (19 Dec 2026, off the phone, small coders on a 4-core CPU):** 8 coding tasks of 4 to 6 functions each (lumber list, stud count, paint, stairs, concrete and others), graded by running 35 hidden tests, 2 tries each (1 for Qwen 2.5, the slowest here). The same plan was used for every way of working:

  | Coder | Whole program at once | Chat, one step per message | Scribe | Scribe without the check |
  |---|---|---|---|---|
  | Qwen 3 1.7B (2 tries) | 49/70 tests, prompt up to 369 | 48/70, prompt up to 2,591 | **51/70**, prompt up to 483 | 47/70 |
  | Qwen 2.5 1.5B (1 try) | 19/35, up to 365 | **20/35**, up to 2,857 | 18/35, up to 501 | 17/35 |
  | Qwen 3 0.6B (2 tries) | **27/70** | **27/70** | 13/70 | 11/70 |

  Time per task (1.7B): chat 103 s, whole at once 32 s, scribe 20 s.

  What it shows: on jobs this short, the scribe doesn't make the code more right. With the 1.5B to 1.7B coders it scored about the same as working without it (within a couple of tests). What it does change is size and speed: the coder's prompt stays flat, about a fifth of the chat way's by the last step, and the 1.7B run was about 5 times faster than the chat way. The hands' check is what helps the score: turning it off cost 1 to 4 tests. A 0.6B coder did clearly worse with the scribe, because it often couldn't write a step in the expected shape, and one stuck step stops the line. So the scribe fits a coder of about 1.5B and up, which is what the phone uses (Qwen 2.5 Coder 1.5B or 7B). The real test is a longer job: past about 6 steps the chat way starts dropping old turns, while the scribe's notes keep every part. That wasn't tested yet.
  Honest limits: these are my own small tasks. Some fixes to the hands' check were made after looking at the first runs on these same tasks. Qwen 2.5 Coder itself wasn't reachable from the test machine, so similar models stood in. The check can't run code on the phone, and it hasn't been tried on the phone yet.

### 22. Merge by itself
- **Built:** 19 Dec 2026, app PR 142 (not yet tried on the phone).
- **What it does:** decides by itself, from the numbers in the training report, when to merge (3 cells grown since the last merge, newest lessons learned, every old job at 90%+), how small (start at 6 cells, one fewer after each merge that passes, never a size that failed), and when to throw a merge away (4 checks without passing, or no new best in 2 checks). The old brain is never touched, and wrong facts may not go up.
- **Result (off the phone, 19 Dec):** light load: 6 merges in 8 rounds, all passed, settled at 4 cells. Heavy load: 6 cells failed and was thrown away, settled at 7 cells. Old skills stayed the same as a copy that never merged, and wrong facts stayed at 0. Details and charts in `docs/verax-design.md`.
- **Research name:** Progress & Compress and CPG (grow, then compress, repeat); picking the smallest size that still passes is a simple form of architecture/size search.
- **Key papers:** Schwarz et al. 2018 (https://arxiv.org/abs/1805.06370); Hung et al. 2019 (https://arxiv.org/abs/1910.06562); Hinton, Vinyals and Dean, *Distilling the Knowledge in a Neural Network*, 2015 (https://arxiv.org/abs/1503.02531).

## Speed-up tests, 19 December 2026

All on the same ~300-lesson brain, with the real engine and app code, off the phone. "Defaults" means self-play, spaced repetition and the nudge on.

| Idea | Research name | Result | Kept? |
|---|---|---|---|
| Train near-duplicate lessons once (lessons one word apart) | Data pruning / deduplication (Lee et al. 2021, https://arxiv.org/abs/2107.06499) | Same scores, same speed. Spaced repetition already rests lessons it knows. | No |
| Train only a small core set (1 or 2 lessons per kind) from scratch | Coreset selection / dataset distillation (Wang et al. 2018, https://arxiv.org/abs/1811.10959) | 1 per kind (42 lessons): new fact wordings still 99-100%, so card wordings compress very well. But small talk and math lessons stay unlearned: the lesson pile sits at 88% vs 98.75% with all 295, and 2 per kind reaches about 95%. No faster per step. | No (the finding stays) |
| Soft targets in a merge (the old brain shows its whole spread of chances) | Knowledge distillation (Hinton et al. 2015) | Same end scores, a bit steadier, but each step was about 3.5 times slower here (the teacher runs too). The test merge started near the bar, so it is weak evidence. | No |
| 8-bit numbers | Quantization (Jacob et al. 2017, https://arxiv.org/abs/1712.05877) | Rounding every weight to 8 bits changed no answer at all (4 bits did: wrong facts 2 to 9). On a trained brain the locked base cells' forward pass is about 2/3 of a step, so 8-bit math there could give up to about 1.5 times the steps per second. Needs new engine code and a phone timing. | Not built yet; promising |
| Early exit (easy problems stop after the first cells) | Early-exit networks (Teerapittayanon et al. 2016, https://arxiv.org/abs/1709.01686) | Doesn't fit Verax: the newest skills live in the last (child) cells, so exiting early skips exactly what is being learned, and it needs an extra answer head that the merge would have to rebuild. The nudge already skips the learning half on sure problems. | No |

### 23. Teaser bank
- **Idea:** 19 Dec 2026. **Built:** 19 Dec 2026 (app PR 144).
- **What it does:** a bank for coding, where a card is a small code sample, not a fact (I call them teasers). When a scribe step passes the hands' check, its function is offered as a teaser. It waits for my OK, like every other card. Only OK'd teasers go to the coder, when a step's words match the teaser's.
- **Research name:** retrieval-augmented code generation; skill library.
- **Key papers:**
  - Parvez et al., *Retrieval Augmented Code Generation and Summarization*, 2021. https://arxiv.org/abs/2108.11601
  - Wang et al., *Voyager: An Open-Ended Embodied Agent with Large Language Models* (keeps a library of code skills that worked and reuses them), 2023. https://arxiv.org/abs/2305.16291
- **Not measured yet.** It needs a few real tasks first, so the bank has something in it.

### 24. A moment of self-reflection (the breath, and stepping back)
- **Idea:** 19 Dec 2026. At work there are moments when I just have to take a moment to breathe. Not upset or mad, just a moment to pull my thoughts together. I wanted Verax to do the same. **Built:** 19 Dec 2026, app PR 149 (not yet tried on the phone).
- **What it does:** two things.
  - **The breath.** Before an answer is final, Verax rereads the question and its own draft against what it really knows: tiny's checked cards and what the hands worked out. Plain rules look for four things: a value that isn't tiny's, an answer that skips the fact it was asked for, "I don't know" when tiny has the card, and a guessed number when tiny has no card. If something looks off, it takes one breath. It writes the answer again with a short note on what looked wrong, and keeps whichever draft has fewer problems. One breath only, never a loop.
  - **Stepping back.** When I push back twice in a row ("that's wrong", "still wrong"), it doesn't keep pushing the same way. It rereads the question I actually asked (so tiny's cards for it come back), is told that its last answers were called wrong, says what it isn't sure of, asks for a missing number instead of guessing, and writes cooler (a lower temperature).
- **Result (off the phone, 19 Dec):** I tested the app's own code with two small borrowed brains (Qwen 3 1.7B and 0.6B, on a cloud CPU), 52 questions asked 3 times each. With the breath, fact answers went from 103 to 105 right of 108 (1.7B) and 103 to 106 (0.6B), and the 0.6B's wrong values went from 5 to 2. It never made a right answer wrong, it almost never fired on jobs (writing, explaining, lists), and it cost about 0.1 s a reply on average. Stepping back: after a brain had guessed twice and been told "That's wrong" and then "Still wrong", it guessed another number 21 times in 24 without stepping back (1.7B) and once with it (0.6B: 24 to 7). Gemma, the phone's real brain, still has to be tested on the phone.
- **Research name:** self-refinement / self-critique (a model checks and rewrites its own draft); verification with tools (the check uses outside facts, not the model's own opinion); step-back prompting (step back to the bigger question before answering).
- **Key papers:**
  - Madaan et al., *Self-Refine: Iterative Refinement with Self-Feedback*, 2023. https://arxiv.org/abs/2303.17651
  - Gou et al., *CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing*, 2023. https://arxiv.org/abs/2305.11738
  - Dhuliawala et al., *Chain-of-Verification Reduces Hallucination in Large Language Models*, 2023. https://arxiv.org/abs/2309.11495
  - Huang et al., *Large Language Models Cannot Self-Correct Reasoning Yet*, 2023 (why the check uses tiny's cards, not the model's own opinion). https://arxiv.org/abs/2310.01798
  - Zheng et al., *Take a Step Back: Evoking Reasoning via Abstraction in Large Language Models*, 2023. https://arxiv.org/abs/2310.06117
- **How mine differs:** the reread is judged by plain rules against checked cards, never by the model grading itself, and there is exactly one breath. Stepping back starts when the person pushes back, not when the model decides to.

## Adding a new idea

When a new idea gets built, add a row to the table and a short section with: my name for it, the date built (commit or PR), what it does in one line, the research name, the key paper with a link, and the honest "found it on my own" mark. Update "Last updated" at the top.
