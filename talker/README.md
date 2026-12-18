# Verax talker

Verax's own talker, built from scratch: random starting weights, its own word list, no borrowed weights. It handles the wording only and holds no facts. When a reply needs a fact, it writes `[tiny: thing kind]` and stops. Tiny's bank answers, the host puts `<fact>value</fact>` right after the ask (or `<fact>unknown</fact>`), and the talker carries on, copying the value word for word.

```
<|user|> how heavy is a sheet of plywood? <|verax|> [tiny: plywood weight]<fact>23 pounds</fact> That would be 23 pounds.<|end|>
```

The talker is never trained to write what goes inside `<fact>`. Those tokens are masked out of its loss, along with the user's turns, so values can only come from tiny.

## Files

- `team_data.py`: scripted team chats (one and two facts, where either fact may be unknown, plus "tiny doesn't know", small talk, and refusing to guess numbers). Test things are never seen in training, and every value is random. Half of the training things are practice names, so the talker has to copy them rather than recall them. These are real, rarer words taken from the stories (2 to 4 pieces each), or syllables when no stories file is given.
- `teacher_chats.py`: optional. A bigger model (default Qwen 3.5 9B, Apache 2.0) writes chats in the Verax style, using `[tiny: ...]` and `{fact}` placeholders. The script fills in random values and drops any chat where Verax would say a number that neither the user nor tiny gave. Verax only learns from the text, so its weights still start random. Switch it off for a "pure" run.
- `talk_format.py`: the chat format and the learn/skip mask.
- `train.py`: trains the SentencePiece word list (8k pieces, digits split, byte fallback, chat marks as single pieces), then a small Llama-shaped model. Part 1 is stories only. Part 2 mixes stories, teacher chats and team chats. It stops by time and saves checkpoints.
- `hands.py`: plain code around the talker that can't invent anything. The **number guard** lets Verax write a digit only if the number it is building came from tiny or from the user's message, so a made-up number can't be written at all (constrained decoding, like tiny's nudge). The **name snap** handles an ask about a name tiny doesn't have: if the user's message has exactly one word tiny does have, the ask is rewritten to that word ("yangtabel" -> "yangtze"), so the talker copies the right name into its sentence. The **ask guard** keeps every ask well formed: inside `[tiny: …]` only letters, at most five words, and `]` only right after "thing kind" with a kind tiny knows, so a broken ask like "[tiny: Sure. The diet of …" can't be written. A strict version (`Talker.strict_ask`) also makes the thing a word from the message. It hurt a weak 1M talker (114 to 75 right asks out of 164), so it is off by default.
- `grow.py`: grows a trained talker to the next size without starting over (see below).
- `eval.py`: tests the talker the way the app would, with a pretend tiny. It reports the share of asks that are right, the share of values copied exactly, and how many replies contain made-up numbers, twice: once for the talker alone and once with the hands. Sample replies and story starts follow.
- `judge_data.py`, `judge.py`: Verax's judge (see below).
- `verax_talker.ipynb`: the Kaggle notebook (GPU). It downloads TinyStories, makes the chats, trains, tests, and writes `verax-talker.gguf` (for llama.cpp on the phone) and `verax-talker.zip` (to grow from later).

## The judge

A second small model, also from scratch, that checks a talker reply against what tiny gave before you see it. It shares only the talker's word list; its weights start random and are its own, so it doesn't share the talker's blind spots. It reads one finished turn and writes a verdict after ` check:`:

```
<|user|> how heavy is oak? <|verax|> [tiny: oak weight]<fact>23 pounds</fact> Oak is 32 pounds.<|end|> check: changed 32 pounds
```

The verdict is `ok`, or up to two problems, each a kind plus the words that are wrong:

| kind | meaning |
|---|---|
| changed | a value tiny gave, written differently (a digit, the unit, another word) |
| made-up | a value nobody gave, not you and not tiny |
| unknown-ignored | tiny said "unknown", but the reply gives a value anyway |
| wrong-thing | a real value from tiny, pinned on the wrong thing |
| left-out | tiny gave a value and the reply doesn't say it |
| no-ask | the reply states a fact without asking tiny |
| wrong-ask | asked tiny for the wrong thing or kind (or a garbled name), or didn't ask |

**Training, in the same Kaggle run as the talker.** The talker's training is unchanged.
- Part A, on the second GPU while the talker trains: scripted good chats, plus copies broken on purpose in each of those ways, so the right verdict is known exactly (`judge_data.py`). It waits for the talker's word list, then starts. With one GPU it runs after the talker.
- Part B, after the talker is done (about 20 minutes): the finished talker answers 6,000 practice chats (half with some randomness, so it slips more). Each reply is labelled with the answer key (`oracle()`, which knows which facts were really needed; the judge never sees that key), and its good replies are also broken on purpose. Scripted examples stay in the mix.
- Things swapped in when breaking a training reply never come from the test things. An early version did that and learned that any new name meant trouble (55% false alarms).

**The honest comparison.** `rule_check()` is what plain code can do without a model: every number must come from you or tiny, every value tiny gave must be copied exactly, and each ask must name a thing and a kind you said. The test (`judge.py test`, `judge-report.txt`) scores rules alone, the judge alone, and both together (flagged by either), on chats about never-seen things, and counts false alarms on good replies. The rules are strong on numbers. Their blind spots are word values (a made-up color or capital), values swapped between two things, and some "tiny said unknown" replies. The judge is for those cases, and for the talker's own odd slips. On the phone the plan is to run both, with ⚠ when either one flags.

Local check (CPU, both models at 1.1M, judge 10 + 6 minutes, talker trained 14 minutes on team chats only), on never-seen things: rules caught 70% of the scripted broken replies, the judge 73%, both together 94%, with 14% false alarms from the judge (rules 0%). On the test talker's own replies: rules 90%, judge 35%, both 95%, judge false alarms 2%. The judge added the word-value and "unknown" cases the rules miss; it was weak on changed digits and swapped values, which need more training than 10 CPU minutes. Kaggle numbers will differ.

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
python team_data.py data 200000 500 TinyStoriesV2-GPT4-valid.txt
python train.py config.json        # keys: see DEFAULTS in train.py
python eval.py verax-talker data/team-test.jsonl report.txt
python llama.cpp/convert_hf_to_gguf.py verax-talker --outfile verax-talker.gguf --outtype f16

# judge (keys: see DEFAULTS in judge.py)
python judge_data.py script data/judge-script.jsonl 300000 11
python judge_data.py script data/judge-script-test.jsonl 3000 12 test
python judge.py train judge-a.json               # {"talker": "verax-talker", "data": {"data/judge-script.jsonl": 1}}
python judge.py replies verax-talker data/team-train.jsonl data/talker-replies.jsonl 6000 0.5
python judge.py label data/talker-replies.jsonl data/judge-talker.jsonl 5
python judge.py train judge-b.json               # "resume": "verax-judge", talker + scripted data
python judge.py test verax-judge judge-report.txt "scripted=data/judge-script-test.jsonl"
```
