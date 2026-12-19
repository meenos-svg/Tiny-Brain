# Verax

A living bank of knowledge.

Don't outsmart it, outfact it.

Verax is Latin for "truthful". It grew out of the tiny-brain experiment.

A from-scratch tiny AI in NumPy, trained on the phone in Termux. It is separate from the Field Brain app (which stays private).

- `tiny-mark.py`: the current prototype. Three cells (Adam, Eve, Keeper) and a pointing eye. The runner knows no thing-words. The hands look the word up in a bank of shelves on storage and lay the card down. New in tiny-mark: before the runner reads a question, the hands mark every word that has a shelf as `#`.
- `tiny-grow-runner.py`: lets a trained tiny-mark runner grow up without starting over. It logs the questions it misses, you label them once (`teach`), and the next dose adds one silent new cell plus any new words, then trains only those while replaying the old jobs. Needs `tiny-mark.py` beside it and a trained `tiny-mark-brain-N.npz`.
- `talker/`: Verax's own talker, built from scratch and trained on Kaggle's free GPU. It does the wording and asks tiny for every fact. See `talker/README.md`.
- `LOG.md`: the running log of what was tried and what it showed.
- `docs/ideas-and-research.md`: my ideas, the date each was built, and the research names and papers they turned out to match. Kept up to date.

## First run on the phone (Termux)

```
pkg install python python-numpy git
git clone https://github.com/meenos-svg/Verax
cd Verax
python tiny-mark.py 12 1     # start 1, about 12 minutes, then a report
```

Then `python tiny-mark.py 12 2` and `python tiny-mark.py 12 3` for starts 2 and 3. Every run carries on from the last. `python tiny-mark.py 0 1` gives the report for start 1 with no training. `python tiny-mark.py chat` lets you talk to it. `python tiny-mark.py words` lists how it can be asked.

## Growing it (after tiny-mark is trained)

```
python tiny-grow-runner.py chat 1      # ask it things; misses are logged ("wrong" logs the last answer)
python tiny-grow-runner.py teach       # say which card each miss wanted, e.g. height
python tiny-grow-runner.py add joist height 9 feet
python tiny-grow-runner.py 12 1        # a 12-minute dose: grows, then trains, then reports
```

Your tiny-mark brain is copied, never changed. The grown one is `tiny-grow-runner-brain-N.npz`.

To get a newer version later: `git pull` inside `Verax`.

It saves `tiny-mark-brain-N.npz`, `tiny-mark-report.txt` and the `tiny-mark-bank/` folder next to the script. Git ignores them, so they stay on the phone.

## Glossary (my words and the usual ML terms)

The code and notes use my own names. This table is for readers who know the standard terms. Where the match is loose it says "related to", not "is".

**The model**
- **runner**: the small model itself. A tiny decoder-only transformer (about 96k parameters) written by hand in NumPy, with its own backprop and Adam optimizer.
- **cell**: one block (attention plus a small MLP) that adds its output to the shared line.
- **shared line**: the residual stream.
- **ring / laps**: the same cells are run twice in a loop, so layers share weights (related to a looped or "universal" transformer).
- **eyes**: attention heads.
- **Adam**: a cell whose two heads attend by place only (queries and keys come from position embeddings, not content). Not the Adam optimizer, which the code also uses.
- **Eve**: a cell whose two heads attend by kind, meaning normal content-based attention.
- **Keeper**: a cell with one place head and one kind head that may only attend to the drawer (the fetched card). Related to cross-attention over a retrieved passage.
- **drawer**: the fixed slot before the question where the fetched card is placed, i.e. the retrieved context.
- **gain**: a learned scalar on each cell's output (related to ReZero / LayerScale).
- **pointing eye / point / `@1`, `@2`**: a pointer head that picks a position in the question instead of a vocabulary word (related to pointer networks / copy attention).
- **words / letters**: the vocabulary of tokens. **`?`** is an unknown-word token; **`#`** marks a word the index has a shelf for (related to entity marking or delexicalisation).
- **nudge / held**: rules applied at decoding time (no empty turn, must point after "look", and once a card is in the drawer only numbers and units on that card may be written). This is constrained decoding, not training.

**Memory and retrieval**
- **bank**: the external memory on storage, outside the model's weights.
- **zones / shelves / cards**: the bank's folders, files and entries (zone = topic folder, shelf = one thing's file, card = one fact sentence).
- **index**: an exact-match lookup table from word to shelf. Not a vector index; no embeddings are used.
- **hands**: the plain code (no model) that does the lookup and places the card. Related to a tool executor in tool-use setups.
- **look / fetch**: the runner writes `look @k card`, which is its tool call; the hands then fetch that card. One question may take up to two looks (multi-hop retrieval).

**Training**
- **dose**: one short training session (about 12 minutes on the phone), resumable from the last save.
- **starts 1-3**: separate training runs from different random seeds, so one lucky run cannot fool the results.
- **quiz / report**: the held-out evaluation and its printed results. "Never-trained shapes" test generalisation to unseen phrasings.
- **junk words**: random filler words added to questions during training (a form of data augmentation).

**Growing (tiny-grow-runner)**
- **miss log**: a log of questions it got wrong or abstained on, collected from use (related to error mining / active learning).
- **teach / lessons**: a person labels each miss with the card it wanted; the thing's name is cut out so the lesson becomes a template for any thing (human-labelled training data).
- **growing a child cell with gain 0**: adding a new block whose output scale starts at zero, so the model's answers are unchanged at the moment of growth (function-preserving network growth, related to Net2Net and zero-initialised residual branches). New words get new embedding rows with a low starting output bias so they are never picked yet.
- **freeze**: old weights are locked; only the new cell and new word rows are trained (frozen weights, related to parameter-efficient fine-tuning).
- **replay**: half of each training batch repeats the old tasks (rehearsal, used against catastrophic forgetting).

**Other**
- **"i do not know that"**: the trained reply when a question names no card it understands (abstention). **"(i lost my way)"** is printed by the hands, not the model, when its moves don't make sense.
- **small talk**: five memorised replies. Not open conversation.
- **teacher Gemma**: lives in the separate Field Brain app, not in this repo. A larger LLM (Gemma) writes question wordings, checks answers against the cards and turns misses into lessons. Related to LLM-generated training data and distillation, but the facts it suggests go to a pile that a person must OK before they are filed or trained on.
