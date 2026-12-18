"""Team practice chats for Verax's talker.

The talker never holds facts. When a reply needs one, it writes
    [tiny: thing kind]
and stops. Tiny's bank answers, and the host puts the answer right after it:
    [tiny: steel density]<fact>7850 kg/m3</fact>
or, when tiny has no card:
    [tiny: steel density]<fact>unknown</fact>
Then the talker carries on and copies the value word for word.

The things used in the test chats never appear in training, and every value
is made up fresh, so the talker can only pass by asking and copying.

Text format of one chat (this is exactly what the model sees):
    <|user|> how heavy is steel?
    <|verax|> [tiny: steel density]<fact>7850 kg/m3</fact> Steel has a density of 7850 kg/m3.<|end|>

Run:  python team_data.py OUT_DIR [N_TRAIN] [N_TEST] [STORIES_TXT]
(STORIES_TXT gives real, rarer words to use as practice names; without it they are made of syllables.)
"""
import json
import os
import random
import sys

USER, VERAX, END = "<|user|>", "<|verax|>", "<|end|>"
ASK, FACT_OPEN, FACT_CLOSE = "[tiny:", "<fact>", "</fact>"
UNKNOWN = "unknown"

# ---- things, by group. Each group lists the kinds tiny might hold for it. ----
GROUPS = {
    "material": (
        "steel concrete brick oak pine maple cedar birch walnut glass copper "
        "aluminum brass bronze granite marble limestone sandstone slate gypsum "
        "drywall plywood asphalt rubber cork clay plaster mortar gravel sand "
        "basalt quartz chalk tin lead zinc nickel iron titanium vinyl nylon "
        "fiberglass bamboo spruce fir hemlock poplar teak mahogany ash elm "
        "terracotta porcelain ceramic acrylic polycarbonate stucco shingle "
        "rebar timber cement lime ice wax"
    ).split(),
    "place": (
        "france spain italy germany norway sweden finland poland greece egypt "
        "kenya ghana nigeria morocco brazil chile peru mexico canada cuba "
        "jamaica japan china india nepal vietnam thailand korea mongolia iran "
        "iraq turkey israel jordan australia fiji samoa iceland ireland wales "
        "scotland portugal austria hungary romania ukraine latvia estonia "
        "argentina colombia bolivia ecuador panama haiti tonga malta cyprus"
    ).split(),
    "body": (
        "mercury venus earth mars jupiter saturn uranus neptune pluto moon sun "
        "everest denali kilimanjaro fuji olympus etna vesuvius matterhorn "
        "nile amazon danube rhine thames volga ganges yangtze mississippi "
        "ontario superior huron erie victoria titicaca baikal sahara gobi"
    ).split(),
    "animal": (
        "elephant giraffe horse cow pig sheep goat dog cat rabbit mouse whale "
        "dolphin shark salmon trout eagle owl sparrow penguin ostrich camel "
        "lion tiger bear wolf fox deer moose bison zebra hippo rhino koala "
        "kangaroo panda otter beaver squirrel turtle frog snake lizard bee ant"
    ).split(),
}
KINDS = {
    "material": {
        "density": ["kg/m3", "lb/ft3"],
        "weight": ["pounds", "kilograms"],
        "melting point": ["C", "F"],
        "price": ["dollars"],
        "strength": ["psi", "MPa"],
        "thickness": ["inches", "mm"],
        "color": None,
    },
    "place": {
        "capital": None,
        "population": ["people"],
        "area": ["square miles", "square km"],
        "language": None,
        "currency": None,
    },
    "body": {
        "height": ["feet", "meters"],
        "length": ["miles", "km"],
        "depth": ["feet", "meters"],
        "diameter": ["miles", "km"],
        "temperature": ["C", "F"],
        "age": ["years"],
    },
    "animal": {
        "weight": ["pounds", "kilograms"],
        "lifespan": ["years"],
        "speed": ["mph", "km/h"],
        "height": ["feet", "meters"],
        "color": None,
        "diet": None,
    },
}
WORD_VALUES = {
    "color": "red blue green grey white black brown yellow orange silver gold tan pink".split(),
    "capital": "Lorvik Maseru Tarnow Belmira Osgard Halden Corvo Sanpera Vintor Ardel Mirek Pella".split(),
    "language": "Finnish Spanish Arabic Hindi Swahili Polish Greek Dutch Tamil Korean Welsh Basque".split(),
    "currency": "euro peso rand yen krona dinar rupee franc lira zloty real shilling".split(),
    "diet": "plants insects fish grass meat seeds fruit leaves".split(),
}
# Plain-English phrase for each kind, used in questions and answers.
KIND_WORDS = {
# Second entry: a "how ... is X?" phrase, or None when there isn't a natural one.
    "density": ["density", "how dense"], "weight": ["weight", "how heavy"],
    "melting point": ["melting point", None], "price": ["price", None],
    "strength": ["strength", "how strong"], "thickness": ["thickness", "how thick"],
    "color": ["color", None], "capital": ["capital", None], "population": ["population", None],
    "area": ["area", "how big"], "language": ["language", None], "currency": ["currency", None],
    "height": ["height", "how tall"], "length": ["length", "how long"],
    "depth": ["depth", "how deep"], "diameter": ["diameter", "how wide"],
    "temperature": ["temperature", "how hot"], "age": ["age", "how old"],
    "lifespan": ["lifespan", None], "speed": ["speed", "how fast"], "diet": ["diet", None],
}


def split_things(seed=7, test_share=0.2):
    """Same split every time: about 1 in 5 things per group is test-only."""
    rng = random.Random(seed)
    train, test = {}, {}
    for g, things in GROUPS.items():
        t = sorted(things)
        rng.shuffle(t)
        n = max(2, int(len(t) * test_share))
        test[g], train[g] = t[:n], t[n:]
    return train, test


def make_value(rng, kind, units):
    if units is None:
        return rng.choice(WORD_VALUES[kind])
    u = rng.choice(units)
    r = rng.random()
    if r < 0.45:
        n = str(rng.randint(1, 99999))
    elif r < 0.75:
        n = f"{rng.randint(0, 999)}.{rng.randint(1, 99)}"
    elif r < 0.9:
        n = f"{rng.randint(1, 999)},{rng.randint(0, 999):03d}"
    else:
        n = str(rng.randint(1, 9))
    return f"{n} {u}"


def cap(s):
    return s[:1].upper() + s[1:]


Q_ONE = [
    "what is the {k} of {t}?", "what's the {k} of {t}", "{t} {k}?", "tell me the {k} of {t}",
    "do you know the {k} of {t}?", "hey, what is the {k} of {t}?", "i need the {k} of {t}",
    "can you look up the {k} of {t}?", "what {k} does {t} have?", "quick one: {t} {k}",
    "whats {t}'s {k}", "any idea about the {k} of {t}?", "give me the {k} for {t} please",
]
Q_PHRASE = ["{p} is {t}?", "{p} is {t}", "do you know {p} {t} is?"]
Q_TWO = [
    "what is the {k1} and {k2} of {t}?", "tell me the {k1} of {t} and the {k1b} of {t2}",
    "compare the {k1} of {t} and {t2}", "{t} {k1} and {k2}?",
]
A_ONE = [
    "The {k} of {t} is {v}.", "{T} has a {k} of {v}.", "Tiny says the {k} of {t} is {v}.",
    "It is {v}.", "{T}: {v}.", "The {k} is {v}.", "Here it is. The {k} of {t} is {v}.",
    "Sure. {T} has a {k} of {v}.", "That would be {v}.", "Sure. The {k} of {t} is {v}.",
    "Tiny has it: the {k} of {t} is {v}.",
]
A_UNKNOWN = [
    "Tiny doesn't have the {k} of {t} yet.", "I don't know the {k} of {t}. Tiny has no card for it.",
    "Tiny has no card for the {k} of {t}, so I won't guess.",
    "Sorry, I don't have that one. You could add a card for the {k} of {t}.",
    "I don't know that yet, and I won't make it up.",
]
SMALL_TALK = [
    ("hi", ["Hi! What do you want to know?", "Hello. Ask me anything and I'll check with tiny."]),
    ("hello", ["Hello! How can I help?", "Hi there."]),
    ("how are you?", ["I'm good, thanks. What are we working on?", "Doing well. What do you need?"]),
    ("thanks", ["You're welcome.", "Any time.", "Glad that helped."]),
    ("thank you!", ["You're welcome!", "No problem."]),
    ("who are you?", ["I'm Verax. I do the talking, and tiny keeps the facts.",
                      "I'm Verax, the talker. Facts come from tiny's bank."]),
    ("what can you do?", ["I can chat and look things up in tiny's bank. If tiny doesn't know, I'll say so."]),
    ("good morning", ["Good morning! What's first today?", "Morning! What do you need?"]),
    ("good night", ["Good night. Talk tomorrow.", "Night! Rest well."]),
    ("are you smart?", ["I'm small. I'm good at talking, and tiny is good at facts."]),
    ("do you make things up?", ["No. If tiny doesn't have a fact, I say I don't know."]),
    ("tell me a joke", ["Why did the brick feel safe? It had good support.",
                        "What did the wall say to the other wall? Meet you at the corner."]),
    ("bye", ["Bye! Talk soon.", "See you later."]),
    ("ok", ["Okay.", "Got it."]),
    ("i'm tired", ["Long day? Take a break if you can.", "Rest up. The facts will still be here."]),
    ("what's your name?", ["My name is Verax.", "Verax."]),
]
GUESS_TRAPS = [  # asks for a number with no thing tiny could hold: don't invent one
    "just guess a number", "make up a number for me", "what is a random big number?",
    "how many stars are there?", "how much does everything weigh?",
]
GUESS_REPLIES = ["I won't make up a number. Ask me about a thing and I'll check with tiny.",
                 "I don't guess numbers. Tiny only gives me checked facts."]


SYLLABLES = ("ba be bi bo bu da de di do ka ke ki ko lo la li mo ma mi na ne no ra re ri ro "
             "sa se so ta te to va ve vo za zo pel tor mar lin dar gen vin bel cor ros tal").split()
INVENT_RATE = 0.5  # share of training things that are practice names: the talker must copy, not recall


PRACTICE_WORDS = []  # real, rarer words (from a stories file); filled by load_practice_words


def load_practice_words(path, exclude):
    """Rarer real words (seen 2-60 times) from a text file. In an 8k word list most of them
    are 2-4 pieces, which is what the talker has to learn to copy."""
    import collections
    import re
    with open(path, encoding="utf-8", errors="ignore") as f:
        counts = collections.Counter(re.findall(r"\b[a-z]{4,12}\b", f.read()))
    words = sorted(w for w, c in counts.items() if 2 <= c <= 60 and w not in exclude)
    PRACTICE_WORDS[:] = words
    return len(words)


def invent_name(rng):
    if PRACTICE_WORDS and rng.random() < 0.85:
        w = rng.choice(PRACTICE_WORDS)
        return w + rng.choice(PRACTICE_WORDS) if rng.random() < 0.15 else w
    return "".join(rng.choice(SYLLABLES) for _ in range(rng.choice([2, 2, 3])))


def pick_thing(rng, things, g, avoid=None):
    while True:
        if things is not None and things.get("_invent") and rng.random() < INVENT_RATE:
            t = invent_name(rng)
        else:
            t = rng.choice(things[g])
        if t != avoid:
            return t


def ask(thing, kind):
    return f"{ASK} {thing} {kind}]"


def fact(v):
    return f"{FACT_OPEN}{v}{FACT_CLOSE}"


def one_fact_chat(rng, things, known_rate=0.85):
    g = rng.choice(list(GROUPS))
    t = pick_thing(rng, things, g)
    kind = rng.choice(list(KINDS[g]))
    kw = KIND_WORDS[kind]
    if rng.random() < 0.25 and kw[1]:
        q = rng.choice(Q_PHRASE).format(p=kw[1], t=t)
    else:
        q = rng.choice(Q_ONE).format(k=kw[0], t=t)
    if rng.random() < 0.3:
        q = cap(q)
    known = rng.random() < known_rate
    if known:
        v = make_value(rng, kind, KINDS[g][kind])
        a = rng.choice(A_ONE).format(k=kw[0], t=t, T=cap(t), v=v)
        reply = ask(t, kind) + fact(v) + " " + a
        facts = [(t, kind, v)]
    else:
        a = rng.choice(A_UNKNOWN).format(k=kw[0], t=t)
        reply = ask(t, kind) + fact(UNKNOWN) + " " + a
        facts = [(t, kind, None)]
    return q, reply, facts


def two_fact_chat(rng, things):
    g = rng.choice(list(GROUPS))
    t = pick_thing(rng, things, g)
    ks = rng.sample(list(KINDS[g]), 2)
    if rng.random() < 0.5:
        t2, k1, k2 = t, ks[0], ks[1]
        q = rng.choice(Q_TWO[:1] + Q_TWO[3:]).format(k1=KIND_WORDS[k1][0], k2=KIND_WORDS[k2][0], t=t)
    else:
        t2 = pick_thing(rng, things, g, avoid=t)
        k1 = k2 = ks[0]
        q = rng.choice(Q_TWO[1:3]).format(k1=KIND_WORDS[k1][0], k1b=KIND_WORDS[k1][0], t=t, t2=t2)
    kw1, kw2 = KIND_WORDS[k1][0], KIND_WORDS[k2][0]
    # each fact can be missing on its own, so "X is A, and Y is B" isn't always two numbers
    v1 = make_value(rng, k1, KINDS[g][k1]) if rng.random() < 0.75 else None
    v2 = make_value(rng, k2, KINDS[g][k2]) if rng.random() < 0.75 else None
    reply = ask(t, k1) + fact(v1 or UNKNOWN) + " " + ask(t2, k2) + fact(v2 or UNKNOWN) + " "
    if v1 and v2:
        reply += f"The {kw1} of {t} is {v1}, and the {kw2} of {t2} is {v2}."
    elif v1:
        reply += rng.choice([f"The {kw1} of {t} is {v1}. Tiny doesn't have the {kw2} of {t2} yet.",
                             f"The {kw1} of {t} is {v1}, but I don't know the {kw2} of {t2}."])
    elif v2:
        reply += rng.choice([f"Tiny doesn't have the {kw1} of {t} yet. The {kw2} of {t2} is {v2}.",
                             f"I don't know the {kw1} of {t}, but the {kw2} of {t2} is {v2}."])
    else:
        reply += f"Tiny doesn't have the {kw1} of {t} or the {kw2} of {t2} yet."
    return q, reply, [(t, k1, v1), (t2, k2, v2)]


def small_talk_chat(rng):
    if rng.random() < 0.2:
        return rng.choice(GUESS_TRAPS), rng.choice(GUESS_REPLIES), []
    q, replies = rng.choice(SMALL_TALK)
    return q, rng.choice(replies), []


def make_chat(rng, things):
    r = rng.random()
    if r < 0.6:
        return one_fact_chat(rng, things)
    if r < 0.8:
        return two_fact_chat(rng, things)
    return small_talk_chat(rng)


def render(q, reply):
    return f"{USER} {q}\n{VERAX} {reply}{END}"


def build(n, things, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        q, reply, facts = make_chat(rng, things)
        out.append({"text": render(q, reply), "user": q, "reply": reply,
                    "facts": [list(f) for f in facts]})
    return out


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "talker-data"
    n_train = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
    n_test = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    os.makedirs(out_dir, exist_ok=True)
    train_things, test_things = split_things()
    train_things["_invent"] = True  # test chats use only real, never-seen things
    if len(sys.argv) > 4:  # a stories file to take practice names from
        all_things = {t for ts in GROUPS.values() for t in ts}
        print("practice words:", load_practice_words(sys.argv[4], all_things))
    for name, n, things, seed in (("team-train", n_train, train_things, 1),
                                  ("team-test", n_test, test_things, 2)):
        rows = build(n, things, seed)
        with open(os.path.join(out_dir, name + ".jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(rows)} chats")
    print("test-only things:", sum(len(v) for v in test_things.values()))


if __name__ == "__main__":
    main()
