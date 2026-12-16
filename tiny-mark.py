#!/usr/bin/env python3
# ============================================================================
# TINY-MARK: tiny-talk, with the hands marking shelf words.
#
# THE ONE CHANGE: before the runner reads anything, the hands check each word
# against the index. A word that has a shelf shows as "#". Any other word the
# runner does not know shows as "?" (junk like "so", "please", or an unfiled
# thing). So the runner no longer has to guess which "?" is the thing from word
# order: it points at the "#". Filing a new thing marks it for free.
#
# The machine is tiny-nudge (the wider runner, the pointing eye, its own loop,
# the bank on storage, the nudge). Four things are new:
#
# 1. IT ANSWERS IN SENTENCES.
#        how deep are the girders        ->  the girder depth is 8 inches
#        (no such card)                  ->  i have no girder depth card
#        are there more girders or joists -> the girder count is bigger
#        bigger 7 12                     ->  12 is bigger
#    The number and unit still have to be on the card in front of it
#    (no guessing). The thing's name is not written by the runner at all: it
#    points at the word in your question and the hands print the shelf's name.
#
# 2. CHAT MODE. Type questions back and forth in one session:
#        python tiny-mark.py chat
#
# 3. MORE WAYS OF ASKING. It trains on 16 or 17 shapes of question per card
#    and 9 for comparing, and the report tests it on shapes it NEVER trained on:
#        the girders are how deep          (how-words after the thing)
#        what is the depth of the girders  (trained pieces, joined a new way)
#        tell me how deep the girders are  (a how-question inside "tell me")
#        girders how deep                  (clipped, no small words)
#        girders or joists which is more
#        tell me which count is bigger girders or joists
#
# 4. A LITTLE SMALL TALK, AND "I DO NOT KNOW THAT".
#    Five kinds of small talk (hello, thanks, who are you, what can you do,
#    bye), each with a fixed reply. And when a question names no card it
#    understands, it should say "i do not know that" instead of fetching.
#    This is NOT conversation. It is five trained replies and one way of
#    admitting it is lost. Real conversation needs a far bigger model and a
#    library of text to read, which this is not.
#
# As before: the runner knows no thing-words (each is "?" to it), new things
# and zones cost no training, and it keeps several separate STARTS so one
# lucky run cannot fool us.
#
# Run it in Termux. It needs nothing else:
#     python tiny-mark.py                  train start 1 about 12 minutes, then report
#     python tiny-mark.py 12 2             train start 2 about 12 minutes
#     python tiny-mark.py 0 2              no training, just the report for start 2
#     python tiny-mark.py 6000s 1          train start 1 for exactly 6000 steps
#     python tiny-mark.py chat             talk to start 1      (chat 2 = start 2)
#     python tiny-mark.py thing girder bridge          a new thing, in a zone (new or old)
#     python tiny-mark.py add girder count 14          file a card
#     python tiny-mark.py add girder depth 8 inches
#     python tiny-mark.py ask the girders are how deep      one question, with its steps
#     python tiny-mark.py words            how it can be asked
#     python tiny-mark.py new              throw away every start (your bank is kept)
# Every run adds to the last. Stop it any time with Ctrl+C; it saves first.
# Saves to tiny-mark-brain-1.npz (-2, -3 ...), keeps your cards in the folder
# tiny-mark-bank/, and writes tiny-mark-report.txt beside it.
# (The numbers on the cards are made up for the test. NOT real building guidance.)
# ============================================================================
import json, os, shutil, sys, tempfile, time

# ---------------------------------------------------------------- settings ---
MINUTES = 12        # length of one run, report included
THREADS = 2         # CPU cores it may use. Low on purpose, to stay cool
REST = 0.10         # share of the time it sits idle, also to stay cool
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = str(THREADS)           # must be set before NumPy loads
import numpy as np

WIDTH = 96          # the shared line every cell reads from and adds to
LAPS = 2            # times the problem goes around the ring of mains
EYES = 2            # eyes per cell
EYE_WIDTH = 16      # size of one eye
THINK = 32          # size of one cell's thinking
POINT = 32          # size of the pointing eye's signals
DRAWER = 10         # room for one fetched card, in words, laid before the problem
MAX_ASK = 10        # longest question, in words
LOG = 18            # room for everything the runner writes: moves, notes, the answer, the end mark
WINDOW = MAX_ASK + 1 + LOG   # the question, "=", then its own writing
BATCH = 64          # fresh problems per training step
LEARNING_RATE = 0.002
QUIZ_EACH = 120     # quiz problems per job
HERE = os.path.dirname(os.path.abspath(__file__))
def brain_file(start):
    return os.path.join(HERE, f"tiny-mark-brain-{start}.npz")
REPORT_FILE = os.path.join(HERE, "tiny-mark-report.txt")
BANK_DIR = os.path.join(HERE, "tiny-mark-bank")
F = np.float32

# ------------------------------------------------------------ 1. the words ---
# The starter things. The runner never sees these names: to it each is "?".
WORLD = {"deck": ["post", "joist", "beam", "rail", "step"],
         "roof": ["rafter", "shingle", "vent", "gutter", "ridge"],
         "wall": ["stud", "plate", "sheet", "brace", "header"],
         "pipe": ["drain", "trap", "valve", "elbow", "union"],
         "floor": ["tile", "plank", "pad", "sill", "strip"]}
# Things and zones used ONLY by the report's bank test.
TEST_WORLD = {"bridge": ["girder", "strut", "pier", "cable", "bearing"],
              "boat": ["keel", "mast", "rudder", "hull", "cleat"],
              "bike": ["spoke", "crank", "fork", "hub", "saddle"],
              "kiln": ["flue", "damper", "burner", "brick", "hearth"],
              "well": ["casing", "pump", "screen", "collar", "seal"]}
CARDS = ["spacing", "depth", "width", "count"]
UNITS = ["feet", "inches"]
MAX_NUMBER = 60
# How a card can be worded ({t} the thing, {n} the number, {u} the unit) ...
SAY = {"spacing": ["{t}s go {n} {u} apart", "set each {t} {n} {u} from the next", "space the {t}s {n} {u}"],
       "depth": ["{t}s sit {n} {u} deep", "bury each {t} {n} {u}", "the {t} depth is {n} {u}"],
       "width": ["each {t} is {n} {u} wide", "use a {n} {u} {t}", "the {t} width is {n} {u}"],
       "count": ["use {n} {t}s", "it takes {n} {t}s", "{n} {t}s are needed"]}
# ... how one card can be asked for (TRAINED). Two families:
#   "how ..." forms, where the how-words ALWAYS come before the thing ...
HOW = {"spacing": ["how far apart are the {t}s", "how far apart is each {t}", "how far apart do the {t}s go"],
       "depth": ["how deep are the {t}s", "how deep is each {t}", "how deep do the {t}s go"],
       "width": ["how wide is the {t}", "how wide is each {t}", "how wide do the {t}s go"],
       "count": ["how many {t}s", "how many of the {t}s", "how many {t}s do i need"]}
#   ... and forms that name the card ({c}), with the thing early, late or in between.
NAMED = ["what is the {t} {c}", "what {c} for the {t}s", "give the {t} {c}", "the {t} {c}", "{t} {c}",
         "for the {t}s what {c}", "the {t} {c} is what", "{c} of the {t}s", "{c} for each {t}",
         "tell me the {t} {c}", "i need the {t} {c}", "{c} on the {t}s", "what {c} do the {t}s need"]
ASK = {c: HOW[c] + [l.replace("{c}", c) for l in NAMED] for c in CARDS}
# ... how two counts can be compared, which takes two fetches (TRAINED) ...
MORE = ["are there more {a}s or {b}s", "more {a}s or {b}s", "which count is bigger {a}s or {b}s", "is it more {a}s or {b}s",
        "bigger count {a}s or {b}s", "do {a}s or {b}s count more", "{a}s against {b}s count",
        "tell me if there are more {a}s or {b}s", "do i need more {a}s or {b}s"]
# ... and the test: four kinds of question shape that are NEVER trained ...
NEW = [("thing first", {"spacing": "the {t}s are how far apart", "depth": "the {t}s are how deep",
                        "width": "the {t} is how wide", "count": "the {t}s are how many"}),
       ("new join", {c: "what is the " + c + " of the {t}s" for c in CARDS}),
       ("tell me how", {"spacing": "tell me how far apart the {t}s are", "depth": "tell me how deep the {t}s are",
                        "width": "tell me how wide the {t} is", "count": "tell me how many {t}s"}),
       ("clipped", {"spacing": "{t}s how far apart", "depth": "{t}s how deep", "width": "{t} how wide", "count": "{t}s how many"})]
NEW_MORE = [("things first", "{a}s or {b}s which is more"), ("tell me which", "tell me which count is bigger {a}s or {b}s")]
# Small talk: (trained wordings, never-trained wordings, the reply).
TALK = [(["hello", "hi", "hello there"], ["hi there"], "hello"),
        (["thanks", "thank you"], ["thanks thank you"], "you are welcome"),
        (["who are you", "what are you"], ["who is it"], "i am the runner i read cards"),
        (["what can you do", "help", "what do you know"], ["what do you do"], "ask me spacing depth width or count"),
        (["bye", "goodbye"], ["bye bye"], "goodbye")]
# Questions that name no card. The right reply is "i do not know that".
# {t} a thing, {x} a junk word. Trained ones, then ones never trained.
LOST = ["what is the {t}", "give the {t}", "the {t}s", "tell me the {t}", "i need the {t}s", "for the {t}s what", "{t}", "{x}", "{x} {x}", "{x} {x} {x}"]
LOST_NEW = ["is the {t} {x}", "do the {t}s go", "the {t} is what", "what {x} the {t}s", "{x} the {t}"]
DONT_KNOW = "i do not know that".split()
JUNK_FRONT = ["so", "ok", "hey", "well", "now"]         # words that mean nothing. To the runner each is "?"
JUNK_BACK = ["then", "please", "today", "again", "mate"]
FORMS = ["trained", "new"]

POINTERS = [f"@{k}" for k in range(1, MAX_ASK + 1)]
_words = ["look", "keep", "say", "none", "bigger", "?", "#", "card", "have", "no", "is"] + CARDS + UNITS + DONT_KNOW
_lines = [l for g in list(SAY.values()) + list(ASK.values()) for l in g] + MORE + [l for _, d in NEW for l in d.values()] \
    + [l for _, l in NEW_MORE] + [l for a, b, r in TALK for l in a + b + [r]] + LOST + LOST_NEW
for _line in _lines:
    _words += [w for w in _line.split() if "{" not in w]
LETTERS = list(dict.fromkeys(_words)) + [str(n) for n in range(1, MAX_NUMBER + 1)] + POINTERS + ["=", "\n", ".", "|"]   # the word list
ID = {w: i for i, w in enumerate(LETTERS)}
END, PAD = ID["\n"], ID["."]
PTR0, QEND = ID["@1"], DRAWER + MAX_ASK                  # first pointer word; where the question field ends
FACT_WORDS = [ID[str(n)] for n in range(1, MAX_NUMBER + 1)] + [ID[u] for u in UNITS]    # may only be written if on the card
SHAPE = f"mark/{POINT}/{WIDTH}/{LAPS}/{EYES}/{EYE_WIDTH}/{THINK}/{WINDOW}/{DRAWER}/{len(LETTERS)}"
SKILLS = ["1 fetch: look", "1 fetch: answer", "1 fetch: no card", "2 fetch: look", "2 fetch: note+look", "2 fetch: note+answer",
          "bigger", "small talk", "do not know"]
MIX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 4, 5, 1]              # training gives the harder jobs extra turns
ALL_THINGS = [t for w in (WORLD, TEST_WORLD) for ts in w.values() for t in ts]
assert not [t for t in ALL_THINGS + JUNK_FRONT + JUNK_BACK if t in ID or t + "s" in ID]
assert max(len(l.split()) for l in _lines) <= MAX_ASK

def tok(words, shelved):
    """What the runner sees: its own words, "#" for a word the index has a
    shelf for, and "?" for every other word. shelved: the index (or a set)."""
    return [w if w in ID else "#" if w in shelved else "?" for w in words]

def make_card(thing, card, rng, n=None):
    """One fact as a sentence, plus the number (and unit) written in it."""
    n = str(int(rng.integers(1, MAX_NUMBER + 1))) if n is None else str(n)
    unit = UNITS[int(rng.integers(0, 2))]
    line = SAY[card][int(rng.integers(0, len(SAY[card])))]
    return line.format(t=thing, n=n, u=unit).split(), ([n] if card == "count" else [n, unit])

def with_junk(words, rng, junk):
    """Adds 0 to 2 junk words on each end. junk: None = sometimes (training),
    False = never, True = always at least one."""
    def how_many():
        r = rng.random()
        return 0 if r < 0.6 else 1 if r < 0.85 else 2
    front, back = (0, 0) if junk is False else (how_many(), how_many())
    if junk and front + back == 0:
        front, back = (1, 0) if rng.random() < 0.5 else (0, 1)
    while len(words) + front + back > MAX_ASK:              # must fit the window
        if back: back -= 1
        else: front -= 1
    return [JUNK_FRONT[int(rng.integers(0, 5))] for _ in range(front)] + words + [JUNK_BACK[int(rng.integers(0, 5))] for _ in range(back)]

def place(words, mark):
    return 1 + [i for i, w in enumerate(words) if w.startswith(mark)][0]      # places count from 1

def pick(rng, xs):
    return xs[int(rng.integers(0, len(xs)))]

def ask_one(rng, things, form="trained", junk=None, thing=None, card=None, new=None):
    """A question about one card. Returns the words, the card kind, the thing and its place."""
    thing = thing or pick(rng, things)
    card = card or pick(rng, CARDS)
    if form != "trained":
        line = NEW[int(rng.integers(0, len(NEW))) if new is None else new][1][card]
    elif rng.random() < 0.4:                                # keep the how-words well practised
        line = pick(rng, HOW[card])
    else:
        line = pick(rng, NAMED).replace("{c}", card)
    q = with_junk(line.format(t="\x01").split(), rng, junk)
    k = place(q, "\x01")
    return [w.replace("\x01", thing) for w in q], card, thing, k

def more_one(rng, things, form="trained", junk=None, pair=None, new=None):
    """A question comparing two counts. Returns the words, both things and their places."""
    if pair is None:
        i, j = rng.choice(len(things), 2, replace=False)
        pair = (things[int(i)], things[int(j)])
    line = pick(rng, MORE) if form == "trained" else NEW_MORE[int(rng.integers(0, len(NEW_MORE))) if new is None else new][1]
    q = with_junk(line.format(a="\x01", b="\x02").split(), rng, junk)
    ka, kb = place(q, "\x01"), place(q, "\x02")
    return [w.replace("\x01", pair[0]).replace("\x02", pair[1]) for w in q], pair, ka, kb

def talk_one(rng, form="trained", junk=None, which=None):
    """A bit of small talk. Returns the words and the reply."""
    trained, new, reply = TALK[int(rng.integers(0, len(TALK))) if which is None else which]
    return with_junk(pick(rng, trained if form == "trained" else new).split(), rng, junk), reply.split()

def lost_one(rng, things, form="trained", junk=None, line=None):
    """A question that names no card."""
    line = line or pick(rng, LOST if form == "trained" else LOST_NEW)
    words = [w.replace("{t}", pick(rng, things)) if "{t}" in w else pick(rng, JUNK_FRONT + JUNK_BACK) if w == "{x}" else w for w in line.split()]
    return with_junk(words, rng, junk)

def pack(items):
    """Lays each problem out as words: the fetched card, the question, what the
    runner has written so far, and what it should write next.
    items: (card, question, written, next)."""
    n = len(items)
    X = np.full((n, DRAWER + WINDOW), PAD, np.int16)
    first = np.zeros(n, np.int64); count = np.zeros(n, np.int64)
    for i, (card, q, log, nxt) in enumerate(items):
        row = ["."] * (DRAWER - 1 - len(card)) + list(card) + ["|"] + list(q) + ["."] * (MAX_ASK - len(q)) + ["="] + list(log) + list(nxt) + ["\n"]
        X[i, :len(row)] = [ID[w] for w in row]
        first[i] = QEND + len(log); count[i] = len(nxt) + 1
    pos = np.arange(DRAWER + WINDOW - 1)[None, :]           # score only what it should write next
    mask = ((pos >= first[:, None]) & (pos < (first + count)[:, None])).astype(F)
    return X, mask

THINGS = [t for ts in WORLD.values() for t in ts]
SHELVED = set(THINGS) | {t + "s" for t in THINGS}        # what training's index holds

def make_batch(n, rng, form="trained", even=False):
    """n fresh problems. Each problem is ONE turn of the loop.
    Training only ever uses form="trained"."""
    skill = np.arange(n) % len(SKILLS) if even else np.array(MIX)[np.arange(n) % len(MIX)]
    items = []
    for i in range(n):
        s = int(skill[i])
        if s <= 2:
            q, card, thing, k = ask_one(rng, THINGS, form)
            look = ["look", f"@{k}", card]
            if s == 0:
                it = ([], tok(q, SHELVED), [], look)
            elif s == 1:
                sentence, ans = make_card(thing, card, rng)
                it = (tok(sentence, SHELVED), tok(q, SHELVED), look, ["say", "the", f"@{k}", card, "is"] + ans)
            else:
                it = (["none"], tok(q, SHELVED), look, ["say", "i", "have", "no", f"@{k}", card, "card"])
        elif s <= 5:
            q, pair, ka, kb = more_one(rng, THINGS, form)
            n1, n2 = (str(int(x) + 1) for x in rng.choice(MAX_NUMBER, 2, replace=False))
            look1, look2 = ["look", f"@{ka}", "count"], ["look", f"@{kb}", "count"]
            missing = rng.random() < 0.15                   # sometimes the card is not there
            if s == 3:
                it = ([], tok(q, SHELVED), [], look1)
            elif s == 4:
                it = (["none"], tok(q, SHELVED), look1, ["say", "i", "have", "no", f"@{ka}", "count", "card"]) if missing else \
                     (tok(make_card(pair[0], "count", rng, n1)[0], SHELVED), tok(q, SHELVED), look1, ["keep", n1] + look2)
            else:
                log = look1 + ["keep", n1] + look2
                it = (["none"], tok(q, SHELVED), log, ["say", "i", "have", "no", f"@{kb}", "count", "card"]) if missing else \
                     (tok(make_card(pair[1], "count", rng, n2)[0], SHELVED), tok(q, SHELVED), log,
                      ["keep", n2, "say", "the", f"@{ka if int(n1) > int(n2) else kb}", "count", "is", "bigger"])
        elif s == 6:
            a, b = (str(int(x) + 1) for x in rng.choice(MAX_NUMBER, 2, replace=False))
            it = ([], ["bigger", a, b], [], ["say", max(a, b, key=int), "is", "bigger"])
        elif s == 7:
            q, reply = talk_one(rng, form)
            it = ([], tok(q, SHELVED), [], ["say"] + reply)
        else:
            it = ([], tok(lost_one(rng, THINGS, form), SHELVED), [], ["say"] + DONT_KNOW)
        items.append(it)
    X, mask = pack(items)
    return X, mask, skill

# -------------------------------------------------------------- 2. cells ---
# A cell's eyes are listed as letters: "p" looks by place, "k" looks by kind.
# Adam is "pp", Eve is "kk", a child is "pk".
CELL_KEYS = ("n1g", "n1b", "qp", "kp", "qk", "kk", "v_w", "v_b", "att_w", "att_b",
             "n2g", "n2b", "up_w", "up_b", "down_w", "down_b", "gain")

def new_cell(eyes, rng):
    r = lambda *shape: (rng.standard_normal(shape) * 0.02).astype(F)
    n_p, n_k = eyes.count("p"), eyes.count("k")
    h = (n_p + n_k) * EYE_WIDTH
    return {"n1g": np.ones(WIDTH, F), "n1b": np.zeros(WIDTH, F),
            "qp": r(WIDTH, n_p * EYE_WIDTH), "kp": r(WIDTH, n_p * EYE_WIDTH),     # place eyes: where to look
            "qk": r(WIDTH, n_k * EYE_WIDTH), "kk": r(WIDTH, n_k * EYE_WIDTH),     # kind eyes: what to look for
            "v_w": r(WIDTH, h), "v_b": np.zeros(h, F),                            # what an eye brings back
            "att_w": r(h, WIDTH), "att_b": np.zeros(WIDTH, F),
            "n2g": np.ones(WIDTH, F), "n2b": np.zeros(WIDTH, F),
            "up_w": r(WIDTH, THINK), "up_b": np.zeros(THINK, F),                  # the thinking
            "down_w": r(THINK, WIDTH), "down_b": np.zeros(WIDTH, F),
            "gain": np.ones(1, F)}                                                # how loud the cell is

def new_brain(rng):
    r = lambda *shape: (rng.standard_normal(shape) * 0.02).astype(F)
    V = len(LETTERS)
    p = {"letter": r(V, WIDTH), "position": r(DRAWER + WINDOW, WIDTH),
         "out_w": r(WIDTH, V), "out_b": np.zeros(V, F),
         "end_g": np.ones(WIDTH, F), "end_b": np.zeros(WIDTH, F),
         "ptr_q": r(WIDTH, POINT), "ptr_k": r(WIDTH, POINT)}            # the pointing eye: looking-for, and what-I-am
    family = [{"name": "Adam", "eyes": "pp", "sees": "problem"},      # the problem and its own notes
              {"name": "Eve", "eyes": "kk", "sees": "problem"},
              {"name": "Keeper", "eyes": "pk", "sees": "archive"}]     # only the fetched card
    for j, member in enumerate(family):                 # one ring: the same cells are used on every lap
        for k, v in new_cell(member["eyes"], rng).items():
            p[f"c{j}.{k}"] = v
    return p, family

def views(T):
    """What each kind of eye may look at. Adam and Eve never see the drawer.
    Inside the question every word sees the whole question; after it, they
    see the question and what has been written so far. The Keeper sees the
    drawer and never the problem."""
    r, c = np.arange(T)[:, None], np.arange(T)[None, :]
    own = r == c
    problem = ((c >= DRAWER) & ((c <= r) | ((r < QEND) & (c < QEND)))) | own
    archive = ((c < DRAWER) & (r >= DRAWER)) | (own & (r < DRAWER))
    return {"problem": np.where(problem, 0, -1e9).astype(F), "archive": np.where(archive, 0, -1e9).astype(F)}

def sizes(p, family):
    total = sum(v.size for v in p.values())
    per = [sum(p[f"c{j}.{k}"].size for k in CELL_KEYS) for j in range(len(family))]
    return total, per

# ------------------------------------------------- 3. running it forwards ---
def norm_f(x, g, b):
    xc = x - x.mean(-1, keepdims=True)
    s = 1.0 / np.sqrt((xc * xc).mean(-1, keepdims=True) + 1e-5)
    y = xc * s
    return y * g + b, (y, s)

def norm_b(d, g, c):
    y, s = c
    dy = d * g
    return (s * (dy - dy.mean(-1, keepdims=True) - y * (dy * y).mean(-1, keepdims=True)),
            (d * y).sum((0, 1)), d.sum((0, 1)))

def cell_f(p, pre, eyes, x, P, hide):
    """One cell: look, then think. Returns what it adds to the shared line."""
    n, T, _ = x.shape
    d = EYE_WIDTH
    n_p, n_k = eyes.count("p"), eyes.count("k")
    h = n_p + n_k
    scale = F(1.0 / np.sqrt(d))
    a, c1 = norm_f(x, p[pre + "n1g"], p[pre + "n1b"])
    v = (a @ p[pre + "v_w"] + p[pre + "v_b"]).reshape(n, T, h, d).transpose(0, 2, 1, 3)
    parts = []; qp = kp = None
    qk = kk = None
    if n_p:                                              # place eyes see only positions
        qp = (P @ p[pre + "qp"]).reshape(T, n_p, d).transpose(1, 0, 2)
        kp = (P @ p[pre + "kp"]).reshape(T, n_p, d).transpose(1, 0, 2)
        parts.append(np.broadcast_to((qp @ kp.transpose(0, 2, 1)) * scale, (n, n_p, T, T)))
    if n_k:                                              # kind eyes see what is written
        qk = (a @ p[pre + "qk"]).reshape(n, T, n_k, d).transpose(0, 2, 1, 3)
        kk = (a @ p[pre + "kk"]).reshape(n, T, n_k, d).transpose(0, 2, 1, 3)
        parts.append((qk @ kk.transpose(0, 1, 3, 2)) * scale)
    att = np.concatenate(parts, 1) + hide                # only what this cell is allowed to see
    att = np.exp(att - att.max(-1, keepdims=True))
    att /= att.sum(-1, keepdims=True)
    o = (att @ v).transpose(0, 2, 1, 3).reshape(n, T, h * d)
    oc = o @ p[pre + "att_w"] + p[pre + "att_b"]
    m, c2 = norm_f(x + oc, p[pre + "n2g"], p[pre + "n2b"])
    hid = np.maximum(m @ p[pre + "up_w"] + p[pre + "up_b"], 0)
    out = oc + hid @ p[pre + "down_w"] + p[pre + "down_b"]
    return out, (a, c1, v, qp, kp, qk, kk, att, o, m, c2, hid, out)

def cell_b(p, pre, eyes, dxn, P, cache, g):
    """Works out which way to nudge one cell's numbers. Returns the slope it
    passes back to the shared line and to the positions."""
    a, c1, v, qp, kp, qk, kk, att, o, m, c2, hid, out = cache
    n, T, _ = a.shape
    d = EYE_WIDTH
    n_p, n_k = eyes.count("p"), eyes.count("k")
    h = n_p + n_k
    scale = F(1.0 / np.sqrt(d))
    gain = p[pre + "gain"][0]
    g[pre + "gain"] = np.array([(dxn * out).sum()])
    dout = dxn * gain
    g[pre + "down_w"] = hid.reshape(-1, THINK).T @ dout.reshape(-1, WIDTH); g[pre + "down_b"] = dout.sum((0, 1))
    dh = (dout @ p[pre + "down_w"].T) * (hid > 0)
    g[pre + "up_w"] = m.reshape(-1, WIDTH).T @ dh.reshape(-1, THINK); g[pre + "up_b"] = dh.sum((0, 1))
    dz, g[pre + "n2g"], g[pre + "n2b"] = norm_b(dh @ p[pre + "up_w"].T, p[pre + "n2g"], c2)
    doc = dout + dz
    g[pre + "att_w"] = o.reshape(-1, h * d).T @ doc.reshape(-1, WIDTH); g[pre + "att_b"] = doc.sum((0, 1))
    do = (doc @ p[pre + "att_w"].T).reshape(n, T, h, d).transpose(0, 2, 1, 3)
    datt = do @ v.transpose(0, 1, 3, 2)
    dv = (att.transpose(0, 1, 3, 2) @ do).transpose(0, 2, 1, 3).reshape(n, T, h * d)
    ds = att * (datt - (datt * att).sum(-1, keepdims=True)) * scale
    g[pre + "v_w"] = a.reshape(-1, WIDTH).T @ dv.reshape(-1, h * d); g[pre + "v_b"] = dv.sum((0, 1))
    da = dv @ p[pre + "v_w"].T
    dP = np.zeros_like(P)
    if n_p:
        dsp = ds[:, :n_p].sum(0)
        dq = (dsp @ kp).transpose(1, 0, 2).reshape(T, n_p * d)
        dk = (dsp.transpose(0, 2, 1) @ qp).transpose(1, 0, 2).reshape(T, n_p * d)
        g[pre + "qp"] = P.T @ dq; g[pre + "kp"] = P.T @ dk
        dP = dq @ p[pre + "qp"].T + dk @ p[pre + "kp"].T
    else:
        g[pre + "qp"] = np.zeros_like(p[pre + "qp"]); g[pre + "kp"] = np.zeros_like(p[pre + "kp"])
    if n_k:
        dsk = ds[:, n_p:]
        dq = (dsk @ kk).transpose(0, 2, 1, 3).reshape(n, T, n_k * d)
        dk = (dsk.transpose(0, 1, 3, 2) @ qk).transpose(0, 2, 1, 3).reshape(n, T, n_k * d)
        g[pre + "qk"] = a.reshape(-1, WIDTH).T @ dq.reshape(-1, n_k * d)
        g[pre + "kk"] = a.reshape(-1, WIDTH).T @ dk.reshape(-1, n_k * d)
        da = da + dq @ p[pre + "qk"].T + dk @ p[pre + "kk"].T
    else:
        g[pre + "qk"] = np.zeros_like(p[pre + "qk"]); g[pre + "kk"] = np.zeros_like(p[pre + "kk"])
    dx, g[pre + "n1g"], g[pre + "n1b"] = norm_b(da, p[pre + "n1g"], c1)
    return dx + dz, dP

def forward(p, family, X, silent=()):
    """X: letters in. silent: mains switched off for this run (by number).
    Returns a score for every possible next letter at every position."""
    n, T = X.shape
    P = p["position"][:T]
    x = p["letter"][X] + P
    see = views(T)
    C = {"X": X, "L": []}
    for lap in range(LAPS):                               # around the ring again, same cells
        caches, add = [], 0
        for j, member in enumerate(family):
            if j in silent:
                caches.append(None); continue
            out, c = cell_f(p, f"c{j}.", member["eyes"], x, P, see[member["sees"]])
            add = add + out * p[f"c{j}.gain"][0]
            caches.append(c)
        x = x + add                                       # every main adds to the same line
        C["L"].append(caches)
    f, cf = norm_f(x, p["end_g"], p["end_b"])
    C["f"], C["cf"] = f, cf
    logits = f @ p["out_w"] + p["out_b"]
    # The pointing eye: match what this position is looking for against what
    # each word of the question is. That match IS the score for "@1", "@2" ...
    u, v = f @ p["ptr_q"], f[:, DRAWER:QEND] @ p["ptr_k"]
    logits[:, :, PTR0:PTR0 + MAX_ASK] = (u @ v.transpose(0, 2, 1)) * F(1.0 / np.sqrt(POINT))
    C["u"], C["v"] = u, v
    return logits, C

def miss_and_slopes(p, family, X, mask):
    """One practice round: how wrong it was, and which way to nudge every number."""
    logits, C = forward(p, family, X[:, :-1])
    n, T, V = logits.shape
    P = p["position"][:T]
    target = X[:, 1:].astype(np.int64)
    z = logits - logits.max(-1, keepdims=True)
    pr = np.exp(z); pr /= pr.sum(-1, keepdims=True)
    count = max(mask.sum(), 1)
    picked = pr[np.arange(n)[:, None], np.arange(T)[None, :], target]
    miss = float(-(np.log(picked + 1e-12) * mask).sum() / count)
    g = {}
    dl = pr; dl[np.arange(n)[:, None], np.arange(T)[None, :], target] -= 1
    dl *= (mask / count)[:, :, None]
    ds = dl[:, :, PTR0:PTR0 + MAX_ASK] * F(1.0 / np.sqrt(POINT))     # the pointing eye's share
    dl[:, :, PTR0:PTR0 + MAX_ASK] = 0
    g["out_w"] = C["f"].reshape(-1, WIDTH).T @ dl.reshape(-1, V); g["out_b"] = dl.sum((0, 1))
    du, dv = ds @ C["v"], ds.transpose(0, 2, 1) @ C["u"]
    g["ptr_q"] = C["f"].reshape(-1, WIDTH).T @ du.reshape(-1, POINT)
    g["ptr_k"] = C["f"][:, DRAWER:QEND].reshape(-1, WIDTH).T @ dv.reshape(-1, POINT)
    df = dl @ p["out_w"].T + du @ p["ptr_q"].T
    df[:, DRAWER:QEND] += dv @ p["ptr_k"].T
    dx, g["end_g"], g["end_b"] = norm_b(df, p["end_g"], C["cf"])
    dP = np.zeros_like(P)
    for lap in reversed(range(LAPS)):
        back = 0
        for j, member in enumerate(family):
            one = {}                                      # the same cell was used on every lap, so its slopes add up
            dxc, dPc = cell_b(p, f"c{j}.", member["eyes"], dx, P, C["L"][lap][j], one)
            for k, v in one.items():
                g[k] = g[k] + v if k in g else v
            back = back + dxc; dP = dP + dPc
        dx = dx + back
    g["position"] = np.zeros_like(p["position"]); g["position"][:T] = dx.sum(0) + dP
    g["letter"] = np.zeros_like(p["letter"])
    np.add.at(g["letter"], C["X"].astype(np.int64), dx)
    return miss, g

def train_step(p, family, opt, step, X, mask):
    miss, g = miss_and_slopes(p, family, X, mask)
    for k in p:                                             # the "Adam" update rule (not the cell)
        if "m." + k not in opt:
            opt["m." + k] = np.zeros_like(p[k]); opt["v." + k] = np.zeros_like(p[k])
        t = step + 1
        rate = LEARNING_RATE * min(1.0, t / 100) * (5.0 if k.endswith(".gain") else 1.0)
        gk = g[k].astype(F)
        opt["m." + k] = 0.9 * opt["m." + k] + 0.1 * gk
        opt["v." + k] = 0.999 * opt["v." + k] + 0.001 * gk * gk
        p[k] -= (rate * (opt["m." + k] / (1 - 0.9 ** t)) /
                 (np.sqrt(opt["v." + k] / (1 - 0.999 ** t)) + 1e-8)).astype(F)
    return miss

# ------------------------------------------------------------- 4. the quiz ---
def grade(p, family, quiz, silent=()):
    """True/False per quiz problem: did it write the WHOLE turn right?"""
    X, mask = quiz[0], quiz[1]
    out = []
    for s in range(0, len(X), 350):
        logits, _ = forward(p, family, X[s:s + 350, :-1], silent)
        out.append(((logits.argmax(-1) == X[s:s + 350, 1:]) | (mask[s:s + 350] == 0)).all(1))
    return np.concatenate(out)

def per_skill(right, skill):
    return [100.0 * right[skill == s].mean() for s in range(len(SKILLS))]

def write_out(p, family, card, question, log, held):
    """One turn: lets the mains write words one at a time until the end mark.
    held: once a card is in the drawer, numbers and units not on it are barred."""
    row = ["."] * (DRAWER - 1 - len(card)) + list(card) + ["|"] + list(question) + ["."] * (MAX_ASK - len(question)) + ["="] + list(log)
    ids = [ID[w] for w in row]
    X = np.full((1, DRAWER + WINDOW), PAD, np.int16)
    barred = [i for i in FACT_WORDS if LETTERS[i] not in card] if (held and card) else []
    barred += list(range(PTR0 + len(question), PTR0 + MAX_ASK))       # cannot point past the end of the question
    out = []
    while len(ids) < DRAWER + WINDOW and len(out) < 10:
        X[0, :len(ids)] = ids
        scores = forward(p, family, X[:, :len(ids)])[0][0, -1]
        scores[barred] = -1e9
        if not out:
            scores[[END, PAD]] = -1e9                       # the nudge: a turn may not be empty
        if out[-1:] == ["look"]:
            scores[:PTR0] = -1e9; scores[PTR0 + MAX_ASK:] = -1e9      # after "look" it must point at a word
        nxt = int(scores.argmax())
        if nxt in (END, PAD):
            break
        ids.append(nxt); out.append(LETTERS[nxt])
        if out[-3:-2] == ["look"]:
            break                                           # a look is complete: the hands act at once
    return out

# The bank on storage:  <bank>/index.json        word -> [zone, shelf]
#                       <bank>/<zone>/<shelf>.json   that shelf's cards
def read_index(bank):
    path = os.path.join(bank, "index.json")
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}

def bank_thing(bank, thing, zone):
    os.makedirs(os.path.join(bank, zone), exist_ok=True)
    index = read_index(bank)
    index[thing] = index[thing + "s"] = [zone, thing]       # one or many, same shelf
    json.dump(index, open(os.path.join(bank, "index.json"), "w", encoding="utf-8"))

def bank_add(bank, thing, card, sentence):
    zone = read_index(bank)[thing][0]
    path = os.path.join(bank, zone, thing + ".json")
    shelf = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    shelf[card] = " ".join(sentence)
    json.dump(shelf, open(path, "w", encoding="utf-8"))

def fetch(bank, index, word, card):
    """The hands: find the exact word in the index, load the ONE shelf it
    names and take the card named. No model involved.
    Returns the card's words (or none) and the bytes of the shelf loaded."""
    where = index.get(word)
    if not where:
        return ["none"], 0
    path = os.path.join(bank, where[0], where[1] + ".json")
    if not os.path.exists(path):
        return ["none"], 0
    text = json.load(open(path, encoding="utf-8")).get(card)
    return (text.split() if text else ["none"]), os.path.getsize(path)

def bank_size(bank):
    shelves = cards = size = 0
    for zone in os.listdir(bank) if os.path.isdir(bank) else []:
        if not os.path.isdir(os.path.join(bank, zone)):
            continue
        for f in os.listdir(os.path.join(bank, zone)):
            path = os.path.join(bank, zone, f)
            shelves += 1; size += os.path.getsize(path); cards += len(json.load(open(path, encoding="utf-8")))
    return shelves, cards, size

LOST_WAY = ["(i", "lost", "my", "way)"]                     # said by the hands, never by the runner

def solve(p, family, question, bank, held=True):
    """One question, start to finish. The runner decides every move.
    Returns the answer, the turns (what it wrote, what the hands laid down),
    the looks it made, and the bytes loaded."""
    index = read_index(bank)
    q = tok(question, index)
    log, card, turns, looks, loaded = [], [], [], [], 0
    for _ in range(3):
        out = write_out(p, family, card, q, log, held)
        log += out
        if "say" in out:                                    # finished. A pointed word is printed as its shelf's name
            ans = [index.get(question[int(w[1:]) - 1], [0, question[int(w[1:]) - 1]])[1] if w in POINTERS else w for w in out[out.index("say") + 1:]]
            turns.append((out, None))
            return ans, turns, looks, loaded
        ok = out[-3:-2] == ["look"] and out[-2] in POINTERS and out[-1] in CARDS \
            and (len(out) == 3 or (len(out) == 5 and out[0] == "keep")) and len(looks) < 2
        if not ok:
            turns.append((out, None))
            return LOST_WAY, turns, looks, loaded           # lost its way: say so, don't guess
        word = question[int(out[-2][1:]) - 1]
        raw, size = fetch(bank, index, word, out[-1])
        looks.append((word, out[-1])); loaded += size
        turns.append((out, raw))
        card = tok(raw, index)
    return LOST_WAY, turns, looks, loaded

# ------------------------------------------------------- 5. saving, loading ---
def save(p, family, opt, state, start):
    d = {"shape": np.array(SHAPE), "family": np.array(json.dumps(family)), "state": np.array(json.dumps(state))}
    d.update({"p." + k: v for k, v in p.items()})
    d.update({"o." + k: v for k, v in opt.items()})
    tmp = brain_file(start)[:-4] + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, brain_file(start))                      # never leaves a half-written file

def load(start):
    state = {"steps": 0, "history": []}
    if not os.path.exists(brain_file(start)):
        p, family = new_brain(np.random.default_rng(start))
        return p, family, {}, state
    z = np.load(brain_file(start))
    if str(z["shape"]) != SHAPE:
        sys.exit("The saved brain was made with different settings.\n"
                 "Run:  python tiny-mark.py new   to start over.")
    p = {k[2:]: z[k] for k in z.files if k.startswith("p.")}
    opt = {k[2:]: z[k] for k in z.files if k.startswith("o.")}
    return p, json.loads(str(z["family"])), opt, json.loads(str(z["state"]))

# ------------------------------------------------------------ 6. the report ---
def bank_test(p, family):
    """Builds a fresh bank of things and zones the runner has never met, leaves
    some cards out, and asks whole questions. No training."""
    rng = np.random.default_rng(777)
    bank = tempfile.mkdtemp(prefix="tiny-mark-test-")       # a throwaway bank, removed when the test ends
    things = [t for ts in TEST_WORLD.values() for t in ts]
    truth = {}
    for zone, ts in TEST_WORLD.items():
        for thing in ts:
            bank_thing(bank, thing, zone)
            for card in CARDS:
                if rng.random() < 0.8:                      # 1 card in 5 is never filed
                    sentence, ans = make_card(thing, card, rng)
                    bank_add(bank, thing, card, sentence); truth[(thing, card)] = ans
    t = {}
    t["shelves"], t["cards"], t["size"] = bank_size(bank)
    rows, groups = [], []
    def one(name, form, junk, new, every):
        groups.append(name)
        for i, thing in enumerate(things):
            for j, card in enumerate(CARDS):
                if (i + j) % every:
                    continue
                q, _, _, _ = ask_one(rng, things, form, junk, thing, card, new)
                got = truth.get((thing, card))
                rows.append({"g": name, "q": q, "gone": not got,
                             "want": ["the", thing, card, "is"] + got if got else ["i", "have", "no", thing, card, "card"]})
    def two(name, form, junk, new):
        groups.append(name)
        for _ in range(50):
            while True:
                q, (a, b), ka, kb = more_one(rng, things, form, junk, None, new)
                na, nb = truth.get((a, "count")), truth.get((b, "count"))
                if not (na and nb and na == nb):            # no ties
                    break
            want = ["i", "have", "no", a, "count", "card"] if not na else ["i", "have", "no", b, "count", "card"] if not nb \
                else ["the", a if int(na[0]) > int(nb[0]) else b, "count", "is", "bigger"]
            rows.append({"g": name, "q": q, "gone": not (na and nb), "want": want})
    one("1 fetch, plain", "trained", False, None, 1)
    one("1 fetch, junk words", "trained", True, None, 1)
    for k, (name, _) in enumerate(NEW):
        one("  new: " + name, "new", False, k, 2)
    two("2 fetch, plain", "trained", False, None)
    two("2 fetch, junk words", "trained", True, None)
    for k, (name, _) in enumerate(NEW_MORE):
        two("  new: " + name, "new", False, k)
    groups.append("no fetch (bigger)")
    for i in range(40):
        a, b = (str(int(x) + 1) for x in rng.choice(MAX_NUMBER, 2, replace=False))
        rows.append({"g": groups[-1], "q": ["bigger", a, b], "gone": False, "want": [max(a, b, key=int), "is", "bigger"]})
    groups += ["small talk", "  new wordings", "names no card", "  new shapes"]
    for which, (trained, new, reply) in enumerate(TALK):
        for line in trained:
            for junk in (False, True, True):
                rows.append({"g": "small talk", "q": with_junk(line.split(), rng, junk), "gone": False, "want": reply.split()})
        for line in new:
            for junk in (False, True, True, True):
                rows.append({"g": "  new wordings", "q": with_junk(line.split(), rng, junk), "gone": False, "want": reply.split()})
    for name, lines in (("names no card", LOST), ("  new shapes", LOST_NEW)):
        for line in lines:
            for _ in range(6):
                rows.append({"g": name, "q": lost_one(rng, things, junk=False, line=line), "gone": False, "want": DONT_KNOW})
    for r in rows:
        r["ans"], r["turns"], r["looks"], r["loaded"] = solve(p, family, r["q"], bank)
        r["right"] = r["ans"] == r["want"]
        said_nothing = r["ans"][:3] == ["i", "have", "no"] or r["ans"] in (DONT_KNOW, LOST_WAY) or not r["ans"]
        r["wrong_fact"] = (not r["right"]) and not said_nothing
    shutil.rmtree(bank, ignore_errors=True)
    pct = lambda xs: 100.0 * float(np.mean(xs)) if len(xs) else 0.0
    t["rows"], t["groups"] = rows, groups
    for g in groups:
        rs = [r for r in rows if r["g"] == g]
        t[g] = {"n": len(rs), "right": pct([r["right"] for r in rs]), "wrong_fact": pct([r["wrong_fact"] for r in rs])}
    gone = [r for r in rows if r["gone"]]
    t["n_gone"], t["gone"] = len(gone), pct([r["right"] for r in gone])
    t["loaded"] = float(np.mean([r["loaded"] for r in rows if r["g"] == "1 fetch, plain"]))
    return t

def other_starts():
    """What every saved start scored the last time its report ran."""
    out = []
    for f in sorted(os.listdir(HERE)):
        if f.startswith("tiny-mark-brain-") and f.endswith(".npz") and ".tmp" not in f:
            try:
                z = np.load(os.path.join(HERE, f))
                st = json.loads(str(z["state"]))
                if str(z["shape"]) == SHAPE and st.get("last"):
                    out.append((f[len("tiny-mark-brain-"):-4], st))
            except Exception:
                pass
    return out

def show_turns(add, r):
    add("    " + " ".join(r["q"]))
    for out, raw in r["turns"]:
        add("      runner: " + (" ".join(out) or "(nothing)"))
        if raw is not None:
            add("      hands:  " + " ".join(raw))
    add("      answer: " + (" ".join(r["ans"]) or "(nothing)"))
    if not r["right"]:
        add("      WRONG, should be: " + " ".join(r["want"]))

def build_report(p, family, state, quizzes, took, start):
    L = []; add = L.append
    total, per = sizes(p, family)
    steps = state["steps"]
    add("TINY-MARK REPORT")
    add(time.strftime("%Y-%m-%d %H:%M") + f"   this run: {took / 60:.1f} min")
    add(f"Start {start}.  Training steps so far: {steps}")
    add(f"Size: {total:,} numbers, {LAPS} laps, {len(LETTERS)} words known")
    add("(none of them a thing-word)")
    add("")
    pw = {form: per_skill(grade(p, family, quizzes[form]), quizzes[form][2]) for form in FORMS}
    cut = [float(np.mean(per_skill(grade(p, family, quizzes["trained"], (j,)), quizzes["trained"][2]))) for j in range(len(family))]
    add("1. EACH TURN BY ITSELF")
    add(f"   ({QUIZ_EACH} fresh problems per job. Each is handed")
    add("    the right earlier turns. new = question")
    add("    shapes never trained.)")
    add("                        trained   new")
    for s in range(len(SKILLS)):
        add(f"  {SKILLS[s]:<22}{pw['trained'][s]:7.0f}" + (f"{pw['new'][s]:6.0f}" if s != 6 else "     -"))
    add("  With one main switched off (average, trained):")
    add("    " + "   ".join(f"-{m['name']} {c:.0f}" for m, c in zip(family, cut)))
    add("")
    t = bank_test(p, family)
    add("2. WHOLE QUESTIONS, START TO FINISH")
    add(f"  A fresh bank: {t['cards']} cards, {t['shelves']} shelves, 5 zones.")
    add("  Every thing and zone in it is new to the")
    add("  runner. Training used: 0")
    add("  Right = the whole sentence, word for word.")
    add("                         asked right wrong")
    add("                                      fact")
    for g in t["groups"]:
        d = t[g]
        add(f"  {g:<22}{d['n']:6d}{d['right']:5.0f}%{d['wrong_fact']:5.0f}%")
    add("  Indented rows were NEVER trained.")
    add("  wrong fact: it stated something untrue.")
    add("  Not right and no wrong fact = it said it")
    add("  had no card, or did not know.")
    add(f"  Of the {t['n_gone']} questions whose card was missing,")
    add(f"  it said so correctly: {t['gone']:.0f}%")
    add(f"  Loaded per 1-fetch question: 1 shelf, {t['loaded']:.0f}")
    add(f"  bytes, {100 * t['loaded'] / max(1, t['size']):.1f}% of the bank.")
    add("")
    add("3. STEP BY STEP")
    for g, need in (("2 fetch, plain", True), ("  new: " + NEW[0][0], True), ("small talk", False)):
        rs = [r for r in t["rows"] if r["g"] == g and not r["gone"] and (r["looks"] or not need)]
        if rs:
            show_turns(add, rs[0])
    add("")
    add("4. HOW IT GOES WRONG  (first miss in each group)")
    bad = [r for r in t["rows"] if not r["right"]]
    if not bad:
        add("  no misses")
    for g in t["groups"]:
        for r in [r for r in bad if r["g"] == g][:1]:
            add(f"  {g.strip()}:")
            show_turns(add, r)
    add("")
    avg = lambda names: float(np.mean([t[g]["right"] for g in names]))
    cols = [avg(["1 fetch, plain", "1 fetch, junk words"]), avg(["2 fetch, plain", "2 fetch, junk words"]),
            avg(["  new: " + n for n, _ in NEW]), avg(["  new: " + n for n, _ in NEW_MORE]),
            avg(["small talk", "names no card"]), float(np.mean([r["wrong_fact"] for r in t["rows"]]) * 100)]
    state["last"] = {"steps": steps, "cols": cols}
    if not state["history"] or state["history"][-1][0] != steps:
        state["history"].append([steps] + cols)
    head = " steps  1fet 2fet  new  new talk wrong\n                   1fet 2fet      fact"
    line = lambda row: "".join(f"{x:4.0f}%" for x in row)
    add("5. THIS START OVER ITS RUNS  (whole questions right)")
    add("  " + head.replace("\n", "\n  "))
    for row in state["history"][-10:]:
        add(f"  {int(row[0]):6d} " + line(row[1:]))
    add("")
    add("6. ALL STARTS SIDE BY SIDE")
    add("  start" + head.replace("\n", "\n       "))
    seen = dict(other_starts()); seen[str(start)] = state
    for name in sorted(seen):
        last = seen[name]["last"]
        add(f"  {name:>5}{int(last['steps']):6d} " + line(last["cols"]))
    if len(seen) < 3:
        add("  (Fewer than 3 starts so far. Do not trust one start.)")
    return "\n".join(L) + "\n"

# -------------------------------------------------------------- 7. running ---
def own_bank():
    """Your bank. The starter things are filed in it the first time."""
    if not os.path.exists(os.path.join(BANK_DIR, "index.json")):
        for zone, ts in WORLD.items():
            for thing in ts:
                bank_thing(BANK_DIR, thing, zone)
    return read_index(BANK_DIR)

def clean(words):
    return [w for w in (x.lower().strip("?.,!") for x in words) if w]

def chat(start):
    p, family, opt, state = load(start)
    own_bank()
    print(f"Talking to start {start} ({state['steps']} training steps)." + ("  Nothing trained yet, so expect nonsense." if state["steps"] == 0 else ""))
    print(f"Ask in up to {MAX_ASK} words. Type 'steps' to show or hide its thinking, 'quit' to leave.")
    steps = False
    while True:
        try:
            q = clean(input("> ").split())
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not q or q in (["quit"], ["exit"]):
            break
        if q == ["steps"]:
            steps = not steps; print("  (thinking shown)" if steps else "  (thinking hidden)"); continue
        if len(q) > MAX_ASK:
            print(f"  (that is {len(q)} words. I can read {MAX_ASK}.)"); continue
        ans, turns, looks, loaded = solve(p, family, q, BANK_DIR)
        if steps:
            print("  it reads: " + " ".join(tok(q, read_index(BANK_DIR))))
            for out, raw in turns:
                print("  runner: " + (" ".join(out) or "(nothing)"))
                if raw is not None:
                    print("  hands:  " + " ".join(raw))
        print(" ".join(ans) or "(no answer)")

def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else str(MINUTES)
    if arg == "new":
        for f in [os.path.join(HERE, x) for x in os.listdir(HERE) if x.startswith("tiny-mark-brain-")] + [REPORT_FILE]:
            if os.path.exists(f):
                os.remove(f)
        print("Forgotten, every start. The next run starts from random numbers. Your bank is kept."); return
    if arg == "chat":
        chat(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1); return
    if arg == "words":
        index = own_bank()
        zones = {}
        for w, (zone, shelf) in index.items():
            zones.setdefault(zone, set()).add(shelf)
        print("Things in your bank: " + ", ".join(f"{z}: {' '.join(sorted(s))}" for z, s in zones.items()))
        print("Cards: " + " ".join(CARDS) + "\nAsk like (shown for depth; the others work the same way):")
        for l in ASK["depth"] + MORE:
            print("  " + l.format(t="joist", a="joist", b="beam"))
        print("  bigger 7 12\nSmall talk:")
        for trained, new, reply in TALK:
            print("  " + " / ".join(trained) + "   ->   " + reply)
        print("Never trained (the test):")
        for l in [d["depth"] for _, d in NEW] + [l for _, l in NEW_MORE] + [n for _, new, _ in TALK for n in new]:
            print("  " + l.format(t="joist", a="joist", b="beam"))
        return
    if arg == "thing":
        w = [x.lower() for x in sys.argv[2:]]
        if len(w) != 2 or not (w[0].isalpha() and w[1].isalpha()) or w[0] in ID or w[0] + "s" in ID:
            sys.exit("Use: python tiny-mark.py thing girder bridge\n  (a thing, then the zone it belongs to. The thing must not be\n   one of the runner's own words, like 'depth' or 'the'.)")
        own_bank(); bank_thing(BANK_DIR, w[0], w[1])
        print(f"Shelf made: {w[1]} / {w[0]}. No training needed.\nNow file a card:  python tiny-mark.py add {w[0]} count 14"); return
    if arg == "add":
        w = [x.lower() for x in sys.argv[2:]]
        index = own_bank()
        ok = len(w) in (3, 4) and w[0] in index and w[1] in CARDS and w[2].isdigit() and 1 <= int(w[2]) <= MAX_NUMBER
        if ok and w[1] == "count":
            ok = len(w) == 3
        elif ok:
            ok = len(w) == 4 and w[3] in UNITS
        if not ok:
            sys.exit("Use: python tiny-mark.py add joist spacing 8 feet\n"
                     "  thing: one in your bank (see 'python tiny-mark.py words'),\n         or make one first: python tiny-mark.py thing girder bridge\n"
                     f"  card: {' '.join(CARDS)}\n  number: 1 to {MAX_NUMBER}, then feet or inches (count takes no unit)")
        thing = index[w[0]][1]
        sentence = SAY[w[1]][0].format(t=thing, n=w[2], u=w[3] if len(w) == 4 else "").split()
        bank_add(BANK_DIR, thing, w[1], sentence)
        print(f"Filed in {index[w[0]][0]} / {thing} / {w[1]}:  " + " ".join(sentence))
        print("No training needed. Now try:\n  python tiny-mark.py ask " + ASK[w[1]][0].format(t=thing)); return
    if arg == "ask":
        p, family, opt, state = load(1)
        own_bank()
        q = clean(sys.argv[2:])
        if not q or len(q) > MAX_ASK:
            sys.exit(f"Use: python tiny-mark.py ask how deep are the joists   (up to {MAX_ASK} words)\nSee: python tiny-mark.py words")
        if state["steps"] == 0:
            print("(Nothing trained yet, so expect nonsense.)")
        ans, turns, looks, loaded = solve(p, family, q, BANK_DIR)
        print("  it reads: " + " ".join(tok(q, read_index(BANK_DIR))))
        for out, raw in turns:
            print("  runner: " + (" ".join(out) or "(nothing)"))
            if raw is not None:
                print("  hands:  " + " ".join(raw))
        print(f"  shelves loaded: {len(looks)} ({loaded} of {bank_size(BANK_DIR)[2]} bytes of cards)")
        print(" ".join(q) + "  ->  " + (" ".join(ans) or "(no answer)")); return
    try:
        exact = int(arg[:-1]) if arg.endswith("s") else None    # "6000s" means exactly 6000 steps
        minutes = 1e9 if exact else float(arg)
        start_no = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        assert start_no >= 1
    except (ValueError, AssertionError):
        sys.exit("Use a number of minutes and a start number (python tiny-mark.py 12 2),\nor: 0, chat, ask, add, thing, words, new.")
    p, family, opt, state = load(start_no)
    quizzes = {form: make_batch(len(SKILLS) * QUIZ_EACH, np.random.default_rng(12345), form=form, even=True) for form in FORMS}
    small = {form: tuple(x[:len(SKILLS) * 30] for x in quizzes[form]) for form in FORMS}     # 30 per job, for the progress lines
    total, _ = sizes(p, family)
    print(f"Start {start_no}. 3 mains, {LAPS} laps, {total:,} numbers, {len(LETTERS)} words. Starting at step {state['steps']}.")
    print(f"Training {exact} steps." if exact else f"Training about {minutes:g} min." if minutes else "Report only.")
    start = time.time()
    if minutes:
        steps = state["steps"]
        rng = np.random.default_rng(1000 * start_no + steps)
        end_step = steps + exact if exact else None
        stop_at = start + minutes * 60
        pace = None
        last_print = last_save = time.time()
        print("  Turns written right:\n  step  miss  1fetch  2fetch  talk  new shapes")
        try:
            while True:
                t0 = time.time()
                for _ in range(10):
                    X, mask, _ = make_batch(BATCH, rng)
                    miss = train_step(p, family, opt, steps, X, mask)
                    steps += 1
                state["steps"] = steps
                dt = time.time() - t0
                pace = dt if pace is None else 0.8 * pace + 0.2 * dt
                time.sleep(dt * REST / (1 - REST))          # breather, keeps the phone cool
                now = time.time()
                if now - last_print > 40:
                    last_print = now
                    ps = per_skill(grade(p, family, small["trained"]), small["trained"][2])
                    pn = per_skill(grade(p, family, small["new"]), small["new"][2])
                    print(f"{steps:6d}  {miss:4.2f}  {np.mean(ps[:3]):4.0f}%   {np.mean(ps[3:6]):4.0f}%  {np.mean(ps[6:]):4.0f}%    {np.mean(pn[:6]):4.0f}%", flush=True)
                if now - last_save > 90:
                    last_save = now
                    save(p, family, opt, state, start_no)
                if now + 90 + pace * 2 > stop_at or (end_step and steps >= end_step):
                    break
        except KeyboardInterrupt:
            print("\nStopped early. Saving what it has.")
        state["steps"] = steps
        save(p, family, opt, state, start_no)
    text = build_report(p, family, state, quizzes, time.time() - start, start_no)
    save(p, family, opt, state, start_no)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"Report saved: {REPORT_FILE}")
    print(f"Total time: {(time.time() - start) / 60:.1f} min")

if __name__ == "__main__":
    main()
