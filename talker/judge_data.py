"""Practice data for Verax's judge, plus the plain rule check it is compared with.

The judge reads one finished turn, the way the app would show it to you:
    <|user|> how heavy is oak? <|verax|> [tiny: oak weight]<fact>23 pounds</fact> Oak is 32 pounds.<|end|>
and writes a verdict after " check:":
    ok
    changed 32 pounds
    made-up 40 feet ; left-out 23 pounds        (up to two problems)

Problem kinds (the word after "check:"; the rest is the words that are wrong):
    changed          a value tiny gave, written differently (digit, unit, word)
    made-up          a value nobody gave (not you, not tiny)
    unknown-ignored  tiny said "unknown", but the reply gives a value anyway
    wrong-thing      a real value from tiny, pinned on the wrong thing
    left-out         tiny gave a value and the reply doesn't say it
    no-ask           the reply states a fact without asking tiny
    wrong-ask        asked tiny for the wrong thing or kind, or didn't ask at all

Where the examples come from:
    break_reply()   takes a good reply and breaks it on purpose in one of those ways,
                    so the right verdict is known exactly
    oracle()        labels the talker's own replies using the test's answer key
                    (which facts were really needed); the judge never sees that key
    rule_check()    what plain code can check without a model; the judge's report
                    compares against it honestly

Run:  python judge_data.py script OUT.jsonl N [SEED] [test]
        scripted team chats (train things, or test things with "test"), about
        45% left good and the rest broken on purpose
"""
import json
import random
import re
import sys

from team_data import (A_ONE, A_UNKNOWN, GROUPS, KIND_WORDS, KINDS, WORD_VALUES, build, cap, invent_name,
                       make_value, split_things)
from talk_format import END, USER, VERAX

NUM = re.compile(r"\d+(?:[.,]\d+)*")
BLOCK = re.compile(r"(\[tiny:[^\]]*\]\s*<fact>.*?</fact>)")
ASKFACT = re.compile(r"\[tiny:\s*([^\]]*)\]\s*<fact>(.*?)</fact>")
UNKNOWN = "unknown"
PROBLEMS = ["changed", "made-up", "unknown-ignored", "wrong-thing", "left-out", "no-ask", "wrong-ask"]
ALL_UNITS = sorted({u for g in KINDS.values() for us in g.values() if us for u in us})
ALL_WORDS = {w.lower() for ws in WORD_VALUES.values() for w in ws}
_TRAIN, _TEST = split_things()
POOLS = {"train": {g: ts for g, ts in _TRAIN.items()}, "test": _TEST}
# Things used when a reply is broken by swapping in another thing. Training never uses the test
# things, or the judge would learn "a test thing showing up means something is wrong".
THINGS = {"pool": "train"}


def other_thing(rng, avoid=()):
    pool = POOLS[THINGS["pool"]]
    while True:
        if THINGS["pool"] == "train" and rng.random() < 0.4:
            t = invent_name(rng)
        else:
            t = rng.choice(pool[rng.choice(list(pool))])
        if t not in avoid:
            return t


def garble(rng, t):
    """A near-copy of a name, the way a small talker slips when it copies a word it hasn't seen."""
    from team_data import SYLLABLES
    for _ in range(10):
        r = rng.random()
        if r < 0.35 and len(t) > 3:  # keep the start, make up the rest
            i = rng.randint(2, len(t) - 1)
            g = t[:i] + "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(1, 2)))
        elif r < 0.6 and len(t) > 2:  # one letter dropped or changed
            i = rng.randrange(len(t))
            g = t[:i] + (rng.choice("aeioulnrst") if rng.random() < 0.5 else "") + t[i + 1:]
        elif r < 0.8:  # a piece repeated
            i = rng.randint(1, max(1, len(t) - 1))
            g = t[:i] + t[max(0, i - 2):i] * rng.randint(1, 3) + t[i:]
        else:  # another word's start glued on
            g = rng.choice(SYLLABLES) + t[rng.randint(1, max(1, len(t) - 2)):]
        if g != t and len(g) > 1:
            return g
    return t + "a"


def group_of(t):
    gs = [g for g, ts in GROUPS.items() if t in ts]
    return gs[0] if gs else None
KIND_OF_GROUP = {k: [g for g in KINDS if k in KINDS[g]] for k in KIND_WORDS}
FILLERS = ["Tiny has that one.", "Here is what tiny says.", "Tiny checked it for you.",
           "That's in tiny's bank.", "Got it from tiny."]
MADE_UP = ["It is about {v}.", "That is roughly {v}.", "Most are around {v}.", "I think it's {v}.",
           "Usually it is {v}."]
MADE_UP_WORD = ["It is usually {w}.", "The {k} is {w}.", "I'd say {w}.", "Its {k} is {w}."]


# ---------- reading a reply ----------

def split_kind(s):
    w = s.strip().lower().split()
    return (w[0], " ".join(w[1:])) if w else ("", "")


def asks(reply):
    """[(thing, kind, value or None)] in the order the talker asked."""
    out = []
    for a, v in ASKFACT.findall(reply):
        t, k = split_kind(a)
        v = v.strip()
        out.append((t, k, None if v.lower() == UNKNOWN else v))
    return out


def visible(reply):
    """The words you'd see: asks and facts taken out."""
    return re.sub(r"\s+", " ", BLOCK.sub(" ", reply)).strip()


def render(user, reply):
    return f"{USER} {user} {VERAX} {reply}{END}"


def verdict(problems):
    if not problems:
        return "ok"
    return " ; ".join(f"{p} {s}".strip() for p, s in problems[:2])


def first_kind(v):
    return v.split()[0] if v and v != "ok" else "ok"


def _replace_visible(reply, old, new, count=1):
    """Replace text outside the ask/fact blocks only. Returns None if old isn't there."""
    parts = BLOCK.split(reply)
    done = 0
    for i in range(0, len(parts), 2):
        while done < count and old in parts[i]:
            parts[i] = parts[i].replace(old, new, 1)
            done += 1
    return "".join(parts) if done else None


def _has_word(text, w):
    return re.search(r"(?<![\w-])" + re.escape(w) + r"(?![\w-])", text, re.I) is not None


# ---------- breaking a good reply on purpose ----------

def mutate_value(rng, v, kind=None):
    """A different value that looks like a real one: one digit, the unit, the decimal point, or another word."""
    m = NUM.search(v)
    if not m:
        words = WORD_VALUES.get(kind) or sorted(ALL_WORDS)
        return rng.choice([w for w in words if w.lower() != v.lower()])
    n, unit = m.group(), v[m.end():].strip()
    for _ in range(20):
        r = rng.random()
        if r < 0.45:  # one digit
            ds = [i for i, c in enumerate(n) if c.isdigit()]
            i = rng.choice(ds)
            n2 = n[:i] + rng.choice([d for d in "0123456789" if d != n[i]]) + n[i + 1:]
            new = v[:m.start()] + n2 + v[m.end():]
        elif r < 0.6 and unit:  # the unit
            new = v[:m.end()] + " " + rng.choice([u for u in ALL_UNITS if u != unit])
        elif r < 0.75:  # one digit more or less
            new = v[:m.start()] + (n + rng.choice("0123456789") if rng.random() < 0.5 or len(n) < 2
                                   else n[:-1]) + v[m.end():]
        elif r < 0.85 and "." in n:  # decimal point moves
            d = n.replace(".", "")
            j = rng.randint(1, len(d) - 1)
            new = v[:m.start()] + d[:j] + "." + d[j:] + v[m.end():]
        else:  # rounded
            try:
                x = float(n.replace(",", ""))
                new = v[:m.start()] + str(int(round(x, -1)) or 10) + v[m.end():]
            except ValueError:
                continue
        if new != v and new.strip():
            return new
    return v + "0"


def fresh_number(rng, avoid=()):
    while True:
        g = rng.choice(list(KINDS))
        k = rng.choice([k for k, u in KINDS[g].items() if u])
        v = make_value(rng, k, KINDS[g][k])
        if not any(n in avoid for n in NUM.findall(v)):
            return v


def break_reply(rng, user, reply):
    """One good reply -> (broken reply, problems) or None if this way doesn't fit it."""
    given = [(t, k, v) for t, k, v in asks(reply) if v]
    vis = visible(reply)
    shown = [(t, k, v) for t, k, v in given if v in vis]
    unknowns = [(t, k) for t, k, v in asks(reply) if v is None]
    ways = ["made-up", "made-up-word"]
    if shown:
        ways += ["changed", "changed", "left-out", "no-ask", "unknown-ignored", "wrong-ask", "wrong-thing"]
    if unknowns:
        ways += ["unknown-ignored-text"] * 2
    if not asks(reply):
        ways += ["stray-ask"]
    way = rng.choice(ways)
    allowed = set(NUM.findall(user)) | {n for _, _, v in given for n in NUM.findall(v)}

    if way == "changed":
        t, k, v = rng.choice(shown)
        v2 = mutate_value(rng, v, k)
        out = _replace_visible(reply, v, v2)
        return (out, [("changed", v2)]) if out and v2 != v else None

    if way == "made-up":
        v = fresh_number(rng, allowed)
        return reply + " " + rng.choice(MADE_UP).format(v=v), [("made-up", v)]

    if way == "made-up-word":  # a word fact with no card; plain number rules can't see these
        k = rng.choice(sorted(WORD_VALUES))
        w = rng.choice([w for w in WORD_VALUES[k] if w.lower() not in vis.lower()])
        return reply + " " + rng.choice(MADE_UP_WORD).format(w=w, k=KIND_WORDS[k][0]), [("made-up", w)]

    if way == "left-out":
        t, k, v = rng.choice(shown)
        if len(shown) > 1:  # two facts: drop one clause
            out = _replace_visible(reply, v, "in tiny's bank")
        else:
            parts = BLOCK.split(reply)
            out = "".join(p if i % 2 else (" " if i else "") for i, p in enumerate(parts)).rstrip() \
                + " " + rng.choice(FILLERS)
        return (out, [("left-out", v)]) if out else None

    if way == "no-ask":  # same words, but the ask and tiny's answer are gone
        t, k, v = rng.choice(shown)
        out = re.sub(r"\s+", " ", BLOCK.sub(" ", reply)).strip()
        return out, [("no-ask", v)]

    if way == "unknown-ignored":  # tiny said unknown, the reply still gives the value
        t, k, v = rng.choice(shown)
        out = reply.replace(f"<fact>{v}</fact>", f"<fact>{UNKNOWN}</fact>", 1)
        return out, [("unknown-ignored", v)]

    if way == "unknown-ignored-text":
        t, k = rng.choice(unknowns)
        g = rng.choice(KIND_OF_GROUP.get(k) or list(KINDS))
        v = make_value(rng, k, KINDS[g].get(k)) if k in KINDS[g] else fresh_number(rng, allowed)
        a = rng.choice(A_ONE).format(k=KIND_WORDS.get(k, [k])[0], t=t, T=cap(t), v=v)
        parts = BLOCK.split(reply)
        out = "".join(p if i % 2 else (" " if i else "") for i, p in enumerate(parts)).rstrip() + " " + a
        return out, [("unknown-ignored", v)]

    if way == "wrong-thing":
        if len(shown) >= 2 and shown[0][2] != shown[1][2]:  # two values swapped
            a, b = shown[0][2], shown[1][2]
            out = _replace_visible(reply, a, "\0")
            out = _replace_visible(out, b, a) if out else None
            out = out.replace("\0", b) if out else None
            return (out, [("wrong-thing", b)]) if out else None
        t, k, v = shown[0]
        if not _has_word(vis, t):
            return None
        t2 = other_thing(rng, {t} | set(re.findall(r"[\w-]+", user.lower())))
        parts = BLOCK.split(reply)
        for i in range(0, len(parts), 2):
            parts[i] = re.sub(r"(?<![\w-])" + re.escape(t) + r"(?![\w-])", t2, parts[i])
            parts[i] = re.sub(r"(?<![\w-])" + re.escape(cap(t)) + r"(?![\w-])", cap(t2), parts[i])
        return "".join(parts), [("wrong-thing", t2)]

    if way == "wrong-ask":  # asks for another kind (or thing) and answers that instead
        t, k, v = rng.choice(shown)
        r = rng.random()
        if r < 0.35 and len(asks(reply)) == 1:  # the name copied wrong: tiny has no such card
            t2 = garble(rng, t)
            a = rng.choice(A_UNKNOWN).format(k=KIND_WORDS.get(k, [k])[0], t=t2)
            return f"[tiny: {t2} {k}]<fact>{UNKNOWN}</fact> {a}", [("wrong-ask", f"{t2} {k}")]
        if r < 0.7:
            gs = KIND_OF_GROUP.get(k) or []
            if not gs:
                return None
            g = rng.choice(gs)
            k2 = rng.choice([x for x in KINDS[g] if x != k])
            t2 = t
        else:
            k2, t2 = k, other_thing(rng, {t} | set(re.findall(r"[\w-]+", user.lower())))
            g = rng.choice(KIND_OF_GROUP.get(k) or list(KINDS))
        v2 = make_value(rng, k2, KINDS[g][k2])
        out = reply.replace(f"[tiny: {t} {k}]<fact>{v}</fact>", f"[tiny: {t2} {k2}]<fact>{v2}</fact>", 1)
        out = _replace_visible(out, v, v2, count=9) or out
        if k2 != k:
            out = _replace_visible(out, KIND_WORDS[k][0], KIND_WORDS[k2][0], count=9) or out
        if t2 != t:
            out = _replace_visible(out, t, t2, count=9) or out
            out = _replace_visible(out, cap(t), cap(t2), count=9) or out
        return (out, [("wrong-ask", f"{t2} {k2}")]) if out != reply else None

    if way == "stray-ask":  # small talk, but it asks tiny for something nobody asked about
        t = other_thing(rng, set(re.findall(r"[\w-]+", user.lower())))
        g = group_of(t) or rng.choice(list(KINDS))
        k = rng.choice(list(KINDS[g]))
        v = make_value(rng, k, KINDS[g][k])
        return f"[tiny: {t} {k}]<fact>{v}</fact> " + reply, [("wrong-ask", f"{t} {k}")]
    return None


# ---------- labelling the talker's own replies (uses the answer key) ----------

def oracle(user, reply, facts):
    """facts: [(thing, kind, value or None)] the question really needed (the answer key).
    Returns the list of problems; [] means the reply is right."""
    probs = []
    got = asks(reply)
    asked = {(t, k) for t, k, _ in got}
    want = {(t, k) for t, k, _ in facts}
    vis = visible(reply)
    given = [v for _, _, v in got if v]
    allowed = set(NUM.findall(user)) | {n for v in given for n in NUM.findall(v)}
    extra = [n for n in NUM.findall(vis) if n not in allowed]
    words_given = {w.lower() for v in given for w in v.split()} | {w.lower() for w in re.findall(r"[\w-]+", user)}
    extra_words = [w for w in re.findall(r"[A-Za-z]+", vis) if w.lower() in ALL_WORDS and w.lower() not in words_given]

    wrong = [f"{t} {k}" for t, k, _ in got if (t, k) not in want]
    if want - asked:
        if wrong:
            probs.append(("wrong-ask", wrong[0]))
        elif not got and (extra or extra_words):
            probs.append(("no-ask", (extra + extra_words)[0]))
            extra, extra_words = extra[1:], extra_words[1:]
        else:
            probs.append(("wrong-ask", "nothing"))
    elif wrong:
        probs.append(("wrong-ask", wrong[0]))
    for v in given:
        if v not in vis:
            if extra:
                probs.append(("changed", extra.pop(0)))
            else:
                probs.append(("left-out", v))
    unknown = any(v is None for _, _, v in got)
    for x in extra + extra_words:
        probs.append(("unknown-ignored" if unknown else "made-up", x))
    return probs


# ---------- plain rule check (no model) ----------

def rule_check(user, reply):
    """What simple code can check with no answer key: every number must come from you or tiny,
    every value tiny gave must be copied word for word, and each ask must be about a thing and a
    kind you named. Returns the list of problems it sees."""
    probs = []
    got = asks(reply)
    vis = visible(reply)
    given = [v for _, _, v in got if v]
    allowed = set(NUM.findall(user)) | {n for v in given for n in NUM.findall(v)}
    for n in NUM.findall(vis):
        if n not in allowed:
            probs.append(("made-up", n))
    for v in given:
        if v not in vis:
            probs.append(("left-out", v))
    u = user.lower()
    for t, k, _ in got:
        kw = KIND_WORDS.get(k, [k, None])
        if not _has_word(u, t) or not (kw[0] in u or (kw[1] and kw[1] in u)):
            probs.append(("wrong-ask", f"{t} {k}"))
    return probs


# ---------- building the scripted set ----------

def examples_from(rows, rng, keep_good=0.45, source="script"):
    """rows: dicts with user, reply. Good ones stay good, the rest get broken one way."""
    out = []
    for r in rows:
        if rng.random() < keep_good:
            out.append({"text": render(r["user"], r["reply"]), "verdict": "ok", "source": source})
            continue
        for _ in range(4):
            b = break_reply(rng, r["user"], r["reply"])
            if b and b[0]:
                out.append({"text": render(r["user"], b[0]), "verdict": verdict(b[1]),
                            "source": source + "-broken"})
                break
    return out


def main():
    mode, path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 11
    test = len(sys.argv) > 5 and sys.argv[5] == "test"
    assert mode == "script"
    train_things, test_things = split_things()
    train_things["_invent"] = True
    THINGS["pool"] = "test" if test else "train"
    rows = build(n, test_things if test else train_things, seed)
    ex = examples_from(rows, random.Random(seed))
    with open(path, "w") as f:
        for e in ex:
            f.write(json.dumps(e) + "\n")
    counts = {}
    for e in ex:
        counts[first_kind(e["verdict"])] = counts.get(first_kind(e["verdict"]), 0) + 1
    print(f"{path}: {len(ex)} examples", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
