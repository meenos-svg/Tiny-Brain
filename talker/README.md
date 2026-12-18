# Verax talker

Verax's own talker, built from scratch: random starting weights, its own word list, no borrowed weights. It handles the wording only and holds no facts. When a reply needs a fact, it writes `[tiny: thing kind]` and stops. Tiny's bank answers, the host puts `<fact>value</fact>` right after the ask (or `<fact>unknown</fact>`), and the talker carries on, copying the value word for word.

```
<|user|> how heavy is a sheet of plywood? <|verax|> [tiny: plywood weight]<fact>23 pounds</fact> That would be 23 pounds.<|end|>
```

The talker is never trained to write what goes inside `<fact>`. Those tokens are masked out of its loss, along with the user's turns, so values can only come from tiny.

## Files

- `team_data.py`: scripted team chats (one and two facts, "tiny doesn't know", small talk, refusing to guess numbers). Test things are never seen in training, 40% of training things are made-up names (so the talker has to copy them rather than recall them), and every value is random.
- `teacher_chats.py`: optional. A bigger model (default Qwen 3.5 9B, Apache 2.0) writes chats in the Verax style, using `[tiny: ...]` and `{fact}` placeholders. The script fills in random values and drops any chat where Verax would say a number that neither the user nor tiny gave. Verax only learns from the text, so its weights still start random. Switch it off for a "pure" run.
- `talk_format.py`: the chat format and the learn/skip mask.
- `train.py`: trains the SentencePiece word list (8k pieces, digits split, byte fallback, chat marks as single pieces), then a small Llama-shaped model. Part 1 is stories only. Part 2 mixes stories, teacher chats and team chats. It stops by time and saves checkpoints.
- `grow.py`: grows a trained talker to the next size without starting over (see below).
- `eval.py`: tests the talker the way the app would, with a pretend tiny. It reports the share of asks that are right, the share of values copied exactly, and how many replies contain made-up numbers, followed by sample replies and story starts.
- `verax_talker.ipynb`: the Kaggle notebook (GPU). It downloads TinyStories, makes the chats, trains, tests, and writes `verax-talker.gguf` (for llama.cpp on the phone) and `verax-talker.zip` (to grow from later).

## Sizes and growing

| size | hidden | layers | heads | parameters (8k words) |
|---|---|---|---|---|
| micro | 128 | 4 | 2 | about 1.9M |
| small | 192 | 6 | 3 | about 4.2M |
| base | 384 | 8 | 6 | about 17M |
| large | 512 | 12 | 8 | about 43M |

Every head is 64 wide, so each size can grow into the next. New layers start with their two output weights at zero, so they pass their input straight through. New channels, heads and inner neurons write nothing at first, the same as tiny's gain-0 child cells. RMSNorm's scale is multiplied by sqrt(old/new) and its eps by old/new, so the extra zero channels don't change it. The word list stays the same.

`grow.py` checks that the grown talker gives the same next-word odds before any training. On a 1.9M talker, growing to 4.2M and then to 17M changed the log-odds by at most about 4e-6, with the same top word 100% of the time.

## Running it yourself

```
python team_data.py data 200000 500
python train.py config.json        # keys: see DEFAULTS in train.py
python eval.py verax-talker data/team-test.jsonl report.txt
python llama.cpp/convert_hf_to_gguf.py verax-talker --outfile verax-talker.gguf --outtype f16
```
