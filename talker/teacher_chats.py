"""Teacher-written practice chats (distillation by data).

A bigger model (Qwen 3, Gemma, ...) writes short chats in the Verax way.
Verax only learns from the text; it never sees the teacher's weights, so it
still starts from random numbers and keeps its own word list.

The teacher is told: never write a fact or number yourself. Where a fact
belongs, write [tiny: thing kind] and then {fact} where the value goes.
This script then fills each {fact} with a made-up value (Verax must copy, not
know) and throws out any chat where Verax would say a number that neither
the user nor tiny gave.

Run on Kaggle (GPU):
    python teacher_chats.py OUT.jsonl N_CHATS TEACHER [MAX_MINUTES]
TEACHER is a Hugging Face id (Qwen/Qwen3-1.7B) or a local folder
(a Kaggle "Models" input such as /kaggle/input/gemma-4/...).
"""
import json
import random
import re
import sys
import time

from team_data import (ASK, END, FACT_CLOSE, FACT_OPEN, KINDS, USER, VERAX,
                       make_value)

TOPICS = [
    "planning a work day on a building site", "a sore back after lifting", "picking wood for a deck",
    "a rainy day that stopped work", "what to cook for dinner", "a kid's school project about planets",
    "feeling tired after a long week", "fixing a leaky roof", "learning something new",
    "a trip to the hardware store", "a dog that won't stop barking", "how a material compares to another",
    "a question about a country for a quiz", "an animal seen on a walk", "saying good morning",
    "being thanked for help", "a joke to cheer someone up", "keeping a phone cool in a pocket",
    "a customer asking about a quote", "choosing paint for a room", "getting ready for winter",
    "what tiny is and how it helps", "a mistake that needs fixing", "a river or mountain for a trip",
    "a friend's birthday", "cleaning up the garage", "a bird at the window", "a new tool",
    "stress about money", "the weather looking bad", "wanting to learn about metals",
    "small talk at lunch", "how heavy something is to carry", "measuring before cutting",
    "a neighbor asking for advice", "missing a deadline", "a good day at work",
]
STYLES = ["friendly and short", "calm and plain", "warm and encouraging", "brief and practical",
          "a little playful"]
KNOWN_KINDS = sorted({k for g in KINDS.values() for k in g})

PROMPT = """Write a short chat between a User and Verax, a friendly assistant.
Topic: {topic}. Tone: {style}. Length: {turns} turns each.

Rules for Verax:
- Plain, simple English. One to three short sentences per turn.
- Verax NEVER states a fact, number, size, date or measurement from its own memory.
- When Verax needs a fact, it writes [tiny: thing kind] and then uses {{fact}} where the value goes.
  Example: Verax: [tiny: oak density] Oak has a density of {{fact}}, so it is a solid choice.
  Use a one-word thing and a simple kind such as: {kinds}.
- {fact_rule}
- No digits anywhere in Verax's turns except through {{fact}}.
- No lists, no headings, no emojis.

Write only the chat, one turn per line, each line starting with "User:" or "Verax:"."""


def build_prompt(rng):
    fact_rule = rng.choice([
        "Use one [tiny: ...] fact in the chat.",
        "Use two [tiny: ...] facts in the chat.",
        "This chat needs no facts at all; just talk.",
        "Use one [tiny: ...] fact in the chat.",
    ])
    return PROMPT.format(topic=rng.choice(TOPICS), style=rng.choice(STYLES),
                         turns=rng.choice([1, 2, 2, 3]), kinds=", ".join(rng.sample(KNOWN_KINDS, 6)),
                         fact_rule=fact_rule)


TAG = re.compile(r"\[tiny:\s*([a-z][a-z \-]{0,40}?)\s*\]", re.I)
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def units_for(kind):
    for g in KINDS.values():
        if kind in g:
            return g[kind]
    return None


def fill_turn(text, rng):
    """Put a value after each tiny ask and into its {fact}. None if malformed."""
    out, facts, pos = [], [], 0
    tags = list(TAG.finditer(text))
    if text.count("{fact}") != len(tags):
        return None, None
    for i, m in enumerate(tags):
        words = m.group(1).lower().split()
        if len(words) < 2:
            return None, None
        kind = " ".join(words[1:])
        thing = words[0]
        if kind in KNOWN_KINDS:
            v = make_value(rng, kind, units_for(kind))
        else:
            v = str(rng.randint(2, 999))
        end = tags[i + 1].start() if i + 1 < len(tags) else len(text)
        seg = text[m.end():end]
        if seg.count("{fact}") != 1:
            return None, None
        out.append(text[pos:m.start()])
        out.append(f"{ASK} {thing} {kind}]{FACT_OPEN}{v}{FACT_CLOSE}")
        out.append(seg.replace("{fact}", v))
        facts.append([thing, kind, v])
        pos = end
    out.append(text[pos:])
    return "".join(out).strip(), facts


def strip_tags(t):
    return re.sub(r"\[tiny:[^\]]*\]<fact>.*?</fact>", " ", t)


def parse_chat(raw, rng):
    """Teacher text -> one training chat, or None if it breaks a rule."""
    turns = []
    for line in raw.strip().splitlines():
        line = line.strip().replace("**", "")
        if not line:
            continue
        m = re.match(r"^(User|Verax)\s*:\s*(.+)$", line)
        if not m:
            return None
        turns.append((m.group(1), m.group(2).strip()))
    if len(turns) < 2 or turns[0][0] != "User":
        return None
    for i, (who, _) in enumerate(turns):
        if who != ("User" if i % 2 == 0 else "Verax"):
            return None
    if turns[-1][0] != "Verax":
        return None
    parts, facts, user_nums = [], [], set()
    for who, text in turns:
        if len(text) > 400 or not text.isascii():
            return None
        if who == "User":
            if "[tiny" in text or "{fact}" in text:
                return None
            user_nums |= set(NUM.findall(text))
            parts.append(f"{USER} {text}\n")
        else:
            filled, fs = fill_turn(text, rng)
            if filled is None:
                return None
            allowed = user_nums | {n for f in fs for n in NUM.findall(f[2])}
            if any(n not in allowed for n in NUM.findall(strip_tags(filled))):
                return None
            facts += fs
            parts.append(f"{VERAX} {filled}{END}\n")
    text = "".join(parts).rstrip("\n")
    return {"text": text, "facts": facts}


def load_teacher(name):
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(torch_dtype=torch.float16, device_map="auto")
    big = any(s in name.lower() for s in ("9b", "12b", "14b", "26b", "27b", "31b", "8b"))
    if big:  # fits a 16 GB Kaggle GPU only in 4-bit
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(name, **kw)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(name, **kw)
    model.eval()
    return tok, model


def chat_prompt(tok, text):
    msgs = [{"role": "user", "content": text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main():
    import torch
    out_path, n, teacher = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    max_min = float(sys.argv[4]) if len(sys.argv) > 4 else 120
    batch = 48 if not any(s in teacher.lower() for s in ("9b", "12b", "14b", "26b", "27b", "31b")) else 16
    rng = random.Random(11)
    tok, model = load_teacher(teacher)
    kept = tried = 0
    t0 = time.time()
    with open(out_path, "w") as f:
        while kept < n and (time.time() - t0) / 60 < max_min:
            prompts = [chat_prompt(tok, build_prompt(rng)) for _ in range(batch)]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=320, do_sample=True, temperature=0.9,
                                     top_p=0.95, pad_token_id=tok.pad_token_id)
            outs = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for raw in outs:
                tried += 1
                row = parse_chat(raw, rng)
                if row:
                    row["teacher"] = teacher
                    f.write(json.dumps(row) + "\n")
                    kept += 1
            mins = (time.time() - t0) / 60
            print(f"{kept}/{n} kept of {tried} written ({kept / max(tried, 1):.0%}), {mins:.1f} min", flush=True)
    print(f"done: {kept} chats kept, {tried - kept} thrown out")


if __name__ == "__main__":
    main()
