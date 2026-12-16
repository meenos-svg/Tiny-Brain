#!/usr/bin/env python3
# ============================================================================
# TINY-GROW-RUNNER: the tiny-mark runner, able to grow up without starting over.
#
# The runner from tiny-mark is three cells (Adam, Eve, Keeper) on one shared
# line. It is trained once and then stays that size. This file lets it mature
# in small doses, the same way tiny-grow added aisles:
#
# 1. IT KEEPS A MISS LOG.
#    In chat (or "ask"), every question it answers "i do not know that", or
#    loses its way on, is written to tiny-grow-runner-misses.txt. Type "wrong"
#    after any answer to log that one too.
#
# 2. YOU TURN MISSES INTO LESSONS.
#        python tiny-grow-runner.py teach
#    shows each miss and asks which card it wanted (spacing, depth, width,
#    count, or a NEW kind like height). "how tall are the joists" + "height"
#    becomes the lesson  "how tall are the {t}s => height". The thing is cut
#    out, so the lesson works for every thing, filed now or later.
#    Lessons live in tiny-grow-runner-lessons.txt (plain text, edit freely).
#
# 3. A DOSE GROWS IT, THEN TRAINS IT.
#        python tiny-grow-runner.py 12 1
#    If there are lessons it has not had yet, it first GROWS:
#      - a new cell (a child) joins the ring with its loudness ("gain") at 0.
#        It is there, but silent: every old answer stays exactly the same.
#      - new words (like "tall" and "height") get new rows. Their scores
#        start far below the old words, so they are never picked yet.
#    Then it trains: half of each batch is the lessons, half is the old jobs
#    again (replay), so old skills keep being used.
#    FREEZE (on by default): only the new cell and the new word rows move.
#    Every number that was there before growth is locked. Locking is NOT
#    enough on its own: the child shares the line, so without replay it
#    drowned every old skill in the test (LOG.md, 2026-12-16).
#
# The first dose copies tiny-mark-brain-N.npz (it must exist: train tiny-mark
# first). The tiny-mark brain itself is never changed.
#
# Commands:
#     python tiny-grow-runner.py 12 1        a 12-minute dose for start 1 (grows first if needed)
#     python tiny-grow-runner.py 0 1         just the report for start 1
#     python tiny-grow-runner.py chat 1      talk to start 1; misses are logged
#     python tiny-grow-runner.py ask how tall are the joists
#     python tiny-grow-runner.py misses      list the miss log
#     python tiny-grow-runner.py teach       turn misses into lessons
#     python tiny-grow-runner.py add joist height 9 feet   file a card (old or lesson kinds)
#     python tiny-grow-runner.py thing girder bridge       a new thing, as in tiny-mark
#     python tiny-grow-runner.py test 1 A    the growth test from LOG.md, on a copy (see 8.)
# Stop any time with Ctrl+C; it saves first.
# (The numbers on the cards are made up for the test. NOT real building guidance.)
# ============================================================================
import importlib.util, json, os, shutil, sys, tempfile, time

MINUTES = 12        # length of one dose, report included
THREADS = 2         # CPU cores it may use. Low on purpose, to stay cool
REST = 0.10         # share of the time it sits idle, also to stay cool
FREEZE = True       # lock every number that existed before the last growth
REPLAY = 0.5        # share of each batch spent on the old jobs. At 0, the test wiped every old skill
GROW_LR = 0.002     # learning rate while maturing
NEW_SCORE = -5.0    # where a new word's score starts (old words are picked first)
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = str(THREADS)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("tiny_mark", os.path.join(HERE, "tiny-mark.py"))
tm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tm)          # the whole tiny-mark machine: cells, hands, bank, quiz
F = np.float32
BASE_WORDS = len(tm.LETTERS)          # words the tiny-mark runner was born with
BASE_SHAPE = tm.SHAPE

def brain_file(start):
    return os.path.join(HERE, f"tiny-grow-runner-brain-{start}.npz")
REPORT_FILE = os.path.join(HERE, "tiny-grow-runner-report.txt")
MISS_FILE = os.path.join(HERE, "tiny-grow-runner-misses.txt")
LESSON_FILE = os.path.join(HERE, "tiny-grow-runner-lessons.txt")
BANK_DIR = tm.BANK_DIR                # the same bank as tiny-mark: your cards are shared
JUNK = set(tm.JUNK_FRONT + tm.JUNK_BACK)
NEW_SAY = ["the {t} {c} is {n} {u}", "{t} {c} is {n} {u}"]    # how a card of a NEW kind is written

# ------------------------------------------------------- 1. growing words ---
def learn_word(w):
    """Gives the runner a new word at the end of its word list. The pointer
    words and the end marks keep their places, so nothing old moves."""
    if w not in tm.ID:
        tm.ID[w] = len(tm.LETTERS)
        tm.LETTERS.append(w)

def all_cards(state):
    return tm.CARDS + [c for c in state["cards"] if c not in tm.CARDS]

# ------------------------------------------------------------- 2. lessons ---
def thing_in(word, index):
    """If the word names a thing (in the bank or the training things), return
    how it sits in a lesson: {t} or {t}s."""
    shelf = index.get(word, [None, None])[1] if word in index else None
    if shelf is None and word in tm.SHELVED:
        shelf = word[:-1] if word not in tm.THINGS else word
    if shelf is None:
        return None
    return "{t}" if word == shelf else "{t}s"

def make_lesson(question, card, index):
    """A missed question + the card it wanted -> a lesson that works for any
    thing. Returns (lesson, problem) with lesson None when it cannot be used."""
    words = [w for w in tm.clean(question) if w not in JUNK]
    shape = [thing_in(w, index) or w for w in words]
    n = sum(1 for w in shape if w.startswith("{t}"))
    if n != 1:
        return None, "it must name exactly one thing (two-thing questions are not taught yet)"
    if not card.isalpha() or thing_in(card, index) or (card in tm.ID and tm.ID[card] < BASE_WORDS and card not in tm.CARDS):
        return None, f"'{card}' cannot be a card name"
    if len(shape) > tm.MAX_ASK:
        return None, "too long"
    return {"shape": " ".join(shape), "card": card}, None

def read_lessons():
    out = []
    if os.path.exists(LESSON_FILE):
        for line in open(LESSON_FILE, encoding="utf-8"):
            line = line.split("#", 1)[0].strip()
            if "=>" in line:
                left, right = (x.strip() for x in line.split("=>", 1))
                if left and right and "{t}" in left:
                    out.append({"shape": " ".join(left.lower().split()), "card": right.lower()})
    return out

def write_lesson(lesson):
    have = read_lessons()
    if lesson in have:
        return False
    new = not os.path.exists(LESSON_FILE)
    with open(LESSON_FILE, "a", encoding="utf-8") as f:
        if new:
            f.write("# One lesson per line:  question shape => card.  {t} is any thing, {t}s many.\n")
        f.write(f"{lesson['shape']} => {lesson['card']}\n")
    return True

def lesson_words(lessons):
    """Words the lessons need that the runner does not know yet."""
    out = []
    for les in lessons:
        for w in les["shape"].split() + [les["card"]]:
            if "{t}" not in w and w not in tm.ID and w not in out:
                out.append(w)
    return out

def log_miss(question, said):
    with open(MISS_FILE, "a", encoding="utf-8") as f:
        f.write(" ".join(question) + "  ->  " + " ".join(said) + "\n")

def read_misses():
    if not os.path.exists(MISS_FILE):
        return []
    return [l.rstrip("\n").split("  ->  ")[0].split() for l in open(MISS_FILE, encoding="utf-8") if l.strip()]

# --------------------------------------------------- 3. growing the runner ---
def grow(p, family, state, lessons, rng):
    """Adds the new words and one silent cell. Nothing it adds can change an
    old answer: the new cell's gain is 0 and new words score NEW_SCORE."""
    words = lesson_words(lessons)
    V0 = len(tm.LETTERS)
    for w in words:
        learn_word(w)
    add = len(tm.LETTERS) - V0
    if add:
        r = (rng.standard_normal((add, tm.WIDTH)) * 0.02).astype(F)
        p["letter"] = np.concatenate([p["letter"], r])                       # new rows: only read when the word is in a question
        p["out_w"] = np.concatenate([p["out_w"], np.zeros((tm.WIDTH, add), F)], 1)
        p["out_b"] = np.concatenate([p["out_b"], np.full(add, NEW_SCORE, F)])
    j = len(family)
    for k, v in tm.new_cell("pk", rng).items():
        p[f"c{j}.{k}"] = v
    p[f"c{j}.gain"] = np.zeros(1, F)                                          # silent until training turns it up
    family.append({"name": f"Child {j - 2}", "eyes": "pk", "sees": "problem"})
    state["growths"].append({"at": state["steps"], "words_before": V0, "cells_before": j, "new_words": words})
    state["words"] += words
    state["cards"] += [les["card"] for les in lessons if les["card"] not in all_cards(state)]
    state["lessons"] += [l for l in lessons if l not in state["lessons"]]
    state["grow_steps"] = 0

def open_parts(p, state, freeze):
    """Which numbers may move. 1 = may move, 0 = locked."""
    if not freeze or not state["growths"]:
        return {k: 1.0 for k in p}
    g = state["growths"][-1]
    V, cells = g["words_before"], g["cells_before"]
    out = {}
    for k in p:
        if k.startswith("c") and "." in k:
            out[k] = 1.0 if int(k[1:k.index(".")]) >= cells else 0.0
        elif k == "letter":
            out[k] = (np.arange(p[k].shape[0]) >= V).astype(F)[:, None]
        elif k == "out_w":
            out[k] = (np.arange(p[k].shape[1]) >= V).astype(F)[None, :]
        elif k == "out_b":
            out[k] = (np.arange(p[k].shape[0]) >= V).astype(F)
        else:
            out[k] = 0.0
    return out

def train_step(p, family, opt, t, X, mask, parts):
    """tiny-mark's step, except locked numbers do not move at all."""
    miss, g = tm.miss_and_slopes(p, family, X, mask)
    t += 1
    for k in p:
        o = parts[k]
        if isinstance(o, float) and o == 0.0:
            continue
        if "m." + k not in opt:
            opt["m." + k] = np.zeros_like(p[k]); opt["v." + k] = np.zeros_like(p[k])
        rate = GROW_LR * min(1.0, t / 100) * (5.0 if k.endswith(".gain") else 1.0)
        gk = (g[k] * o).astype(F)
        opt["m." + k] = 0.9 * opt["m." + k] + 0.1 * gk
        opt["v." + k] = 0.999 * opt["v." + k] + 0.001 * gk * gk
        p[k] -= (o * rate * (opt["m." + k] / (1 - 0.9 ** t)) / (np.sqrt(opt["v." + k] / (1 - 0.999 ** t)) + 1e-8)).astype(F)
    return miss

# ------------------------------------------------------ 4. lesson problems ---
def lesson_card(thing, card, rng):
    if card in tm.SAY:
        return tm.make_card(thing, card, rng)
    n = str(int(rng.integers(1, tm.MAX_NUMBER + 1)))
    u = tm.UNITS[int(rng.integers(0, 2))]
    return tm.pick(rng, NEW_SAY).format(t=thing, c=card, n=n, u=u).split(), [n] if card == "count" else [n, u]

def lesson_question(rng, shape, thing, junk=None):
    q = tm.with_junk(shape.replace("{t}", "\x01").split(), rng, junk)
    k = tm.place(q, "\x01")
    return [w.replace("\x01", thing) for w in q], k

def lesson_items(n, rng, lessons):
    """One turn of the loop each: look, answer from the card, or say it has no card."""
    items = []
    for _ in range(n):
        les = lessons[int(rng.integers(0, len(lessons)))]
        thing, c = tm.pick(rng, tm.THINGS), les["card"]
        q, k = lesson_question(rng, les["shape"], thing)
        look = ["look", f"@{k}", c]
        r = rng.random()
        if r < 0.35:
            items.append(([], tm.tok(q, tm.SHELVED), [], look))
        elif r < 0.85:
            sentence, ans = lesson_card(thing, c, rng)
            items.append((tm.tok(sentence, tm.SHELVED), tm.tok(q, tm.SHELVED), look, ["say", "the", f"@{k}", c, "is"] + ans))
        else:
            items.append((["none"], tm.tok(q, tm.SHELVED), look, ["say", "i", "have", "no", f"@{k}", c, "card"]))
    return items

def dose_batch(n, rng, lessons, replay):
    n_old = int(round(n * replay))
    X1, m1 = tm.pack(lesson_items(n - n_old, rng, lessons))
    if not n_old:
        return X1, m1
    X0, m0, _ = tm.make_batch(n_old, rng)
    return np.concatenate([X0, X1]), np.concatenate([m0, m1])

# --------------------------------------------- 5. answering, with new cards ---
def solve(p, family, question, bank, cards):
    """tiny-mark's solve, except the hands accept the card kinds it has learned."""
    index = tm.read_index(bank)
    q = tm.tok(question, index)
    log, card, turns, looks = [], [], [], []
    for _ in range(3):
        out = tm.write_out(p, family, card, q, log, True)
        log += out
        if "say" in out:
            ans = [index.get(question[int(w[1:]) - 1], [0, question[int(w[1:]) - 1]])[1] if w in tm.POINTERS else w
                   for w in out[out.index("say") + 1:]]
            turns.append((out, None))
            return ans, turns, looks
        ok = out[-3:-2] == ["look"] and out[-2] in tm.POINTERS and out[-1] in cards \
            and (len(out) == 3 or (len(out) == 5 and out[0] == "keep")) and len(looks) < 2
        if not ok:
            turns.append((out, None))
            return tm.LOST_WAY, turns, looks
        word = question[int(out[-2][1:]) - 1]
        raw, _ = tm.fetch(bank, index, word, out[-1])
        looks.append((word, out[-1]))
        turns.append((out, raw))
        card = tm.tok(raw, index)
    return tm.LOST_WAY, turns, looks

# ------------------------------------------------------- 6. saving, loading ---
def fresh_state():
    return {"steps": 0, "grow_steps": 0, "words": [], "cards": [], "lessons": [], "growths": [], "history": []}

def from_mark(start):
    """Copies a trained tiny-mark brain. The tiny-mark file is not changed."""
    if not os.path.exists(tm.brain_file(start)):
        sys.exit(f"No tiny-mark brain for start {start}. Train it first:  python tiny-mark.py 12 {start}")
    z = np.load(tm.brain_file(start))
    if str(z["shape"]) != BASE_SHAPE:
        sys.exit("That tiny-mark brain was made with different settings.")
    p = {k[2:]: z[k] for k in z.files if k.startswith("p.")}
    st = fresh_state(); st["mark_steps"] = json.loads(str(z["state"]))["steps"]
    return p, json.loads(str(z["family"])), {}, st

def save(p, family, opt, state, path):
    d = {"shape": np.array(BASE_SHAPE), "family": np.array(json.dumps(family)), "state": np.array(json.dumps(state))}
    d.update({"p." + k: v for k, v in p.items()})
    d.update({"o." + k: v for k, v in opt.items()})
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, path)

def load(start):
    if not os.path.exists(brain_file(start)):
        return from_mark(start)
    z = np.load(brain_file(start))
    if str(z["shape"]) != BASE_SHAPE:
        sys.exit("The saved brain was made with different tiny-mark settings.")
    state = json.loads(str(z["state"]))
    for w in state["words"]:
        learn_word(w)                                     # the words it grew, in the same order
    p = {k[2:]: z[k] for k in z.files if k.startswith("p.")}
    opt = {k[2:]: z[k] for k in z.files if k.startswith("o.")}
    return p, json.loads(str(z["family"])), opt, state

# ------------------------------------------------------------- 7. the report ---
def old_summary(t):
    avg = lambda names: float(np.mean([t[g]["right"] for g in names]))
    return {"1 fetch": avg(["1 fetch, plain", "1 fetch, junk words"]),
            "2 fetch": avg(["2 fetch, plain", "2 fetch, junk words"]),
            "new shapes": avg(["  new: " + n for n, _ in tm.NEW] + ["  new: " + n for n, _ in tm.NEW_MORE]),
            "talk + no card": avg(["small talk", "names no card", "  new shapes"]),
            "wrong fact": float(np.mean([r["wrong_fact"] for r in t["rows"]]) * 100)}

def lesson_test(p, family, state, lessons, extra=()):
    """A fresh bank of never-trained things, with cards of every kind the
    lessons name (1 in 5 left out). Asks each lesson shape, plain and with
    junk, plus any extra shapes that were never taught."""
    rng = np.random.default_rng(778)
    bank = tempfile.mkdtemp(prefix="tiny-grow-test-")
    things = [t for ts in tm.TEST_WORLD.values() for t in ts]
    kinds = sorted({l["card"] for l in lessons} | {c for _, c in extra})
    truth = {}
    for zone, ts in tm.TEST_WORLD.items():
        for thing in ts:
            tm.bank_thing(bank, thing, zone)
            for c in kinds:
                if rng.random() < 0.8:
                    sentence, ans = lesson_card(thing, c, rng)
                    tm.bank_add(bank, thing, c, sentence); truth[(thing, c)] = ans
    groups = {}
    def ask(group, shape, c, junk):
        for thing in things:
            q, _ = lesson_question(rng, shape, thing, junk)
            got = truth.get((thing, c))
            want = ["the", thing, c, "is"] + got if got else ["i", "have", "no", thing, c, "card"]
            ans, turns, looks = solve(p, family, q, bank, all_cards(state))
            said_nothing = ans[:3] == ["i", "have", "no"] or ans in (tm.DONT_KNOW, tm.LOST_WAY) or not ans
            groups.setdefault(group, []).append({"q": q, "ans": ans, "want": want, "right": ans == want,
                                                 "wrong_fact": ans != want and not said_nothing, "gone": not got})
    for les in lessons:
        ask("taught shapes", les["shape"], les["card"], False)
        ask("taught, junk words", les["shape"], les["card"], True)
    for shape, c in extra:
        ask("never-taught shapes", shape, c, False)
    shutil.rmtree(bank, ignore_errors=True)
    out = {g: {"n": len(rs), "right": 100.0 * np.mean([r["right"] for r in rs]),
               "wrong_fact": 100.0 * np.mean([r["wrong_fact"] for r in rs])} for g, rs in groups.items()}
    gone = [r for rs in groups.values() for r in rs if r["gone"]]
    out["missing card said"] = {"n": len(gone), "right": 100.0 * np.mean([r["right"] for r in gone]) if gone else 0.0, "wrong_fact": 0.0}
    out["_rows"] = groups
    return out

def build_report(p, family, state, start, took):
    L = []; add = L.append
    total, _ = tm.sizes(p, family)
    add("TINY-GROW-RUNNER REPORT")
    add(time.strftime("%Y-%m-%d %H:%M") + f"   this run: {took / 60:.1f} min")
    add(f"Start {start}. Came from tiny-mark at {state.get('mark_steps', '?')} steps.")
    add(f"Size now: {total:,} numbers, {len(family)} cells, {len(tm.LETTERS)} words")
    add(f"Growths: {len(state['growths'])}   steps since the last: {state['grow_steps']}   freeze: {'on' if FREEZE else 'off'}")
    for g in state["growths"]:
        add(f"  + 1 cell, new words: {' '.join(g['new_words']) or '(none)'}")
    add("")
    t = tm.bank_test(p, family)
    s = old_summary(t)
    add("1. OLD SKILLS (tiny-mark's whole-question test)")
    for k, v in s.items():
        add(f"  {k:<18}{v:5.0f}%")
    add("")
    if state["lessons"]:
        lt = lesson_test(p, family, state, state["lessons"])
        add("2. LESSONS (fresh bank, never-trained things)")
        add("                        asked right wrong fact")
        for g, d in lt.items():
            if not g.startswith("_"):
                add(f"  {g:<22}{d['n']:5d}{d['right']:5.0f}%{d['wrong_fact']:5.0f}%")
        add("  Lessons:")
        for les in state["lessons"]:
            add(f"    {les['shape']} => {les['card']}")
        add("")
    misses = read_misses()
    if misses:
        fixed = 0
        for q in misses:
            ans, _, _ = solve(p, family, q, BANK_DIR, all_cards(state))
            fixed += ans not in (tm.DONT_KNOW, tm.LOST_WAY)
        add(f"3. MISS LOG: {len(misses)} questions; now answered (right or not): {fixed}")
    return "\n".join(L) + "\n"

# ----------------------------------------------- 8. the growth test (LOG.md) ---
# A pretend miss log: questions about a card kind tiny-mark never had.
TEST_LESSONS = [{"shape": "how tall are the {t}s", "card": "height"},
                {"shape": "how tall is each {t}", "card": "height"},
                {"shape": "what is the {t} height", "card": "height"},
                {"shape": "height of the {t}s", "card": "height"}]
TEST_UNTAUGHT = [("the {t}s are how tall", "height"), ("tell me how tall the {t}s are", "height"),
                 ("{t}s how tall", "height"), ("give the {t} height", "height"), ("{t} height", "height"),
                 ("tell me the {t} height", "height")]
ARMS = {"A": ("grow + freeze + replay", True, True, 0.5),
        "B": ("grow + no freeze + replay", True, False, 0.5),
        "C": ("grow + freeze, no replay", True, True, 0.0),
        "D": ("no new cell, no freeze, replay", False, False, 0.5)}
TEST_STEPS = 1500

def run_test(start, arm, steps=TEST_STEPS):
    """Everything on a copy in memory; saves nothing but a json of numbers."""
    name, new_cell, freeze, replay = ARMS[arm]
    p, family, _, state = from_mark(start)
    rng = np.random.default_rng(9000 + start)
    res = {"start": start, "arm": arm, "name": name, "steps": steps}
    t0 = tm.bank_test(p, family)
    res["before"] = old_summary(t0)
    before_ans = [r["ans"] for r in t0["rows"]]
    # The miss log: ask the old runner the height questions.
    pre = lesson_test(p, family, state, TEST_LESSONS)
    rows = [r for g in ("taught shapes",) for r in pre["_rows"][g]]
    res["miss_log"] = {"asked": len(rows), "missed": int(sum(not r["right"] for r in rows)),
                       "said dont know": int(sum(r["ans"] == tm.DONT_KNOW for r in rows)),
                       "lost": int(sum(r["ans"] == tm.LOST_WAY for r in rows)),
                       "wrong fact": int(sum(r["wrong_fact"] for r in rows)), "example": " ".join(rows[0]["q"]) + " -> " + " ".join(rows[0]["ans"])}
    quiz = tm.make_batch(len(tm.SKILLS) * 60, np.random.default_rng(12345), even=True)
    s_before, _ = tm.forward(p, family, quiz[0][:200, :-1])
    if new_cell:
        grow(p, family, state, TEST_LESSONS, rng)
    else:                                                 # words only: the same rows, no cell
        V0 = len(tm.LETTERS)
        words = lesson_words(TEST_LESSONS)
        for w in words:
            learn_word(w)
        add = len(tm.LETTERS) - V0
        p["letter"] = np.concatenate([p["letter"], (rng.standard_normal((add, tm.WIDTH)) * 0.02).astype(F)])
        p["out_w"] = np.concatenate([p["out_w"], np.zeros((tm.WIDTH, add), F)], 1)
        p["out_b"] = np.concatenate([p["out_b"], np.full(add, NEW_SCORE, F)])
        state["words"] += words; state["cards"] += ["height"]; state["lessons"] += TEST_LESSONS
        state["growths"].append({"at": 0, "words_before": V0, "cells_before": len(family), "new_words": words})
    s_after, _ = tm.forward(p, family, quiz[0][:200, :-1])
    t1 = tm.bank_test(p, family)
    res["at_growth"] = old_summary(t1)
    res["noop"] = {"max_score_change": float(np.abs(s_after[:, :, :s_before.shape[2]] - s_before).max()),
                   "answers_changed": int(sum(a != r["ans"] for a, r in zip(before_ans, t1["rows"]))),
                   "new_word_ever_top": int((s_after.argmax(-1) >= s_before.shape[2]).sum())}
    res["size_after"] = tm.sizes(p, family)[0]
    parts = open_parts(p, state, freeze)
    res["moving"] = int(sum((np.broadcast_to(parts[k], p[k].shape) > 0).sum() for k in p))
    opt, clock = {}, time.time()
    for i in range(steps):
        X, mask = dose_batch(tm.BATCH, rng, TEST_LESSONS, replay)
        train_step(p, family, opt, i, X, mask, parts)
    res["minutes"] = (time.time() - clock) / 60
    t2 = tm.bank_test(p, family)
    res["after"] = old_summary(t2)
    res["changed_after"] = int(sum(a != r["ans"] for a, r in zip(before_ans, t2["rows"])))
    res["questions"] = len(before_ans)
    lt = lesson_test(p, family, state, TEST_LESSONS, TEST_UNTAUGHT)
    res["lessons"] = {g: d for g, d in lt.items() if not g.startswith("_")}
    res["lessons_before"] = {g: d for g, d in pre.items() if not g.startswith("_")}
    if new_cell:
        res["child_gain"] = float(p[f"c{len(family) - 1}.gain"][0])
    path = os.path.join(HERE, f"tiny-grow-runner-test-{start}{arm}.json")
    json.dump(res, open(path, "w"), indent=1)
    print(json.dumps(res, indent=1))

# -------------------------------------------------------------- 9. running ---
def chat(start):
    p, family, opt, state = load(start)
    tm.own_bank()
    print(f"Talking to start {start}: {len(family)} cells, {len(state['growths'])} growths. 'wrong' logs the last answer as a miss, 'quit' leaves.")
    last = None
    while True:
        try:
            q = tm.clean(input("> ").split())
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not q or q in (["quit"], ["exit"]):
            break
        if q == ["wrong"]:
            if last:
                log_miss(*last); print("  (logged as a miss)")
            continue
        if len(q) > tm.MAX_ASK:
            print(f"  (that is {len(q)} words. I can read {tm.MAX_ASK}.)"); continue
        ans, _, _ = solve(p, family, q, BANK_DIR, all_cards(state))
        last = (q, ans)
        if ans in (tm.DONT_KNOW, tm.LOST_WAY):
            log_miss(q, ans)
        print(" ".join(ans) or "(no answer)")

def teach():
    misses = read_misses()
    if not misses:
        print("The miss log is empty. Chat with it first:  python tiny-grow-runner.py chat"); return
    index = tm.own_bank()
    keep = []
    print("For each miss, type the card it wanted (" + " ".join(tm.CARDS) + ", or a new kind like height),")
    print("Enter to skip (it stays in the log), or 'drop' to remove it.")
    for q in misses:
        try:
            a = input(" ".join(q) + "  -> card? ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print(); keep.append(q); continue
        if a == "drop":
            continue
        if not a:
            keep.append(q); continue
        lesson, why = make_lesson(q, a, index)
        if not lesson:
            print("  not used: " + why); keep.append(q); continue
        print(("  lesson: " if write_lesson(lesson) else "  already a lesson: ") + f"{lesson['shape']} => {lesson['card']}")
    with open(MISS_FILE, "w", encoding="utf-8") as f:
        f.writelines(" ".join(q) + "  ->  (kept)\n" for q in keep)
    print(f"Lessons are in {os.path.basename(LESSON_FILE)}. Next:  python tiny-grow-runner.py 12 1")

def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else str(MINUTES)
    if arg == "test":
        run_test(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "A",
                 int(sys.argv[4]) if len(sys.argv) > 4 else TEST_STEPS); return
    if arg == "chat":
        chat(int(sys.argv[2]) if len(sys.argv) > 2 else 1); return
    if arg == "teach":
        teach(); return
    if arg == "misses":
        ms = read_misses()
        print("\n".join(" ".join(q) for q in ms) or "(no misses logged)"); return
    if arg == "ask":
        p, family, opt, state = load(1)
        tm.own_bank()
        q = tm.clean(sys.argv[2:])
        ans, turns, _ = solve(p, family, q, BANK_DIR, all_cards(state))
        for out, raw in turns:
            print("  runner: " + (" ".join(out) or "(nothing)"))
            if raw is not None:
                print("  hands:  " + " ".join(raw))
        if ans in (tm.DONT_KNOW, tm.LOST_WAY):
            log_miss(q, ans); print("  (logged as a miss)")
        print(" ".join(q) + "  ->  " + " ".join(ans)); return
    if arg == "thing":
        sys.argv[0] = "tiny-mark.py"; tm.main(); return
    if arg == "add":
        w = [x.lower() for x in sys.argv[2:]]
        index = tm.own_bank()
        cards = tm.CARDS + [l["card"] for l in read_lessons()]
        if not (len(w) in (3, 4) and w[0] in index and w[1] in cards and w[2].isdigit() and 1 <= int(w[2]) <= tm.MAX_NUMBER
                and (len(w) == 3) == (w[1] == "count") and (len(w) == 3 or w[3] in tm.UNITS)):
            sys.exit("Use: python tiny-grow-runner.py add joist height 9 feet\n  card: " + " ".join(cards))
        thing = index[w[0]][1]
        line = tm.SAY[w[1]][0] if w[1] in tm.SAY else NEW_SAY[0]
        sentence = line.format(t=thing, c=w[1], n=w[2], u=w[3] if len(w) == 4 else "").split()
        tm.bank_add(BANK_DIR, thing, w[1], sentence)
        print("Filed: " + " ".join(sentence)); return
    try:
        minutes = float(arg)
        start_no = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    except ValueError:
        sys.exit("Use: python tiny-grow-runner.py 12 1   (or chat, ask, misses, teach, add, thing, test)")
    p, family, opt, state = load(start_no)
    clock = time.time()
    lessons = read_lessons()
    fresh = [l for l in lessons if l not in state["lessons"]]
    if fresh:
        print(f"{len(fresh)} new lessons. Growing: 1 new cell, new words: {' '.join(lesson_words(fresh)) or '(none)'}")
        grow(p, family, state, fresh, np.random.default_rng(len(state["growths"]) * 100 + start_no))
        opt = {}                                            # fresh update rule for the new phase
    if minutes and not state["lessons"]:
        print("Nothing to learn yet: no lessons. Chat with it, then run 'teach'."); minutes = 0
    if minutes:
        parts = open_parts(p, state, FREEZE)
        rng = np.random.default_rng(5000 * start_no + state["steps"])
        moving = int(sum((np.broadcast_to(parts[k], p[k].shape) > 0).sum() for k in p))
        print(f"Training about {minutes:g} min. {moving:,} of {tm.sizes(p, family)[0]:,} numbers may move.")
        stop_at, pace, last_save = clock + minutes * 60, None, time.time()
        try:
            while True:
                t0 = time.time()
                for _ in range(10):
                    X, mask = dose_batch(tm.BATCH, rng, state["lessons"], REPLAY)
                    miss = train_step(p, family, opt, state["grow_steps"], X, mask, parts)
                    state["steps"] += 1; state["grow_steps"] += 1
                dt = time.time() - t0
                pace = dt if pace is None else 0.8 * pace + 0.2 * dt
                time.sleep(dt * REST / (1 - REST))
                if time.time() - last_save > 90:
                    last_save = time.time(); save(p, family, opt, state, brain_file(start_no))
                    print(f"  step {state['grow_steps']:6d}  miss {miss:.3f}", flush=True)
                if time.time() + 150 + pace * 2 > stop_at:
                    break
        except KeyboardInterrupt:
            print("\nStopped early. Saving what it has.")
    save(p, family, opt, state, brain_file(start_no))
    text = build_report(p, family, state, start_no, time.time() - clock)
    open(REPORT_FILE, "w", encoding="utf-8").write(text)
    print("\n" + text + f"Report saved: {REPORT_FILE}")

if __name__ == "__main__":
    main()
