"""Verax's hands: plain code around the talker (no model). They can't invent anything.

number guard  While Verax writes, a digit is allowed only if the number it is
              building is (the start of) a number tiny gave or the user wrote.
              A made-up number can't be written at all. This is constrained
              decoding, like tiny's nudge.
name snap     If Verax asks tiny about a name tiny doesn't have, and the user's
              message has exactly one word that tiny does have (not asked yet),
              the ask is rewritten to that word ("yangtabel" -> "yangtze"). With
              several, it takes the closest spelling if it is close enough. The talker then
              reads the fixed ask, so it copies the right name into its sentence.
"""
import re

NUM = re.compile(r"\d+(?:[.,]\d+)*")
_DONE_ASK = re.compile(r"\[tiny:[^\]]*\]\s*(<fact>.*?</fact>)?")
_OPEN_ASK = re.compile(r"\[tiny:[^\]]*$")


def visible(reply):
    """What the user would read: asks and tiny's answers taken out."""
    return re.sub(r"\s+", " ", _OPEN_ASK.sub(" ", _DONE_ASK.sub(" ", reply)))


def allowed_numbers(user_text, values):
    out = set(NUM.findall(user_text))
    for v in values:
        out |= set(NUM.findall(v))
    return out


def numbers_ok(reply, allowed):
    """True if every number in the visible reply is allowed. A number still being
    written (at the very end, maybe with a trailing , or .) only has to be the
    start of an allowed one."""
    s = visible(reply).rstrip(" ")
    for m in NUM.finditer(s):
        tail = s[m.end():]
        if tail in ("", ".", ","):
            part = s[m.start():]
            if not any(a.startswith(part) for a in allowed) and m.group() not in allowed:
                return False
        elif m.group() not in allowed:
            return False
    return True


def number_will_end(reply, allowed):
    """Before a non-digit piece: the number at the very end must be a whole allowed number."""
    s = visible(reply)
    m = re.search(r"(\d+(?:[.,]\d+)*)$", s)
    return m is None or m.group(1) in allowed


def message_words(user_text):
    words = re.findall(r"[a-z][a-z\-]*", user_text.lower())
    return set(words) | {w[:-2] for w in words if w.endswith("'s")}


def snap(thing, user_text, filed, already=()):
    """filed: things tiny has cards for; already: things asked earlier in this reply.
    Returns the thing to ask about. Only ever picks a word the user actually wrote."""
    if thing in filed:
        return thing
    hits = sorted(t for t in filed if t in message_words(user_text) and t not in already)
    if len(hits) == 1:
        return hits[0]
    if hits:  # more than one: the closest spelling, if it is close enough
        import difflib
        best = max(hits, key=lambda t: difflib.SequenceMatcher(None, thing, t).ratio())
        if difflib.SequenceMatcher(None, thing, best).ratio() >= 0.5:
            return best
    return thing


def ask_forms(user_text, kinds):
    """Every ask the talker may write: one or two words from the message, a kind tiny knows, then ]."""
    raw = re.findall(r"[A-Za-z][A-Za-z\-]*", user_text)
    things = set(raw) | {w.lower() for w in raw}
    low = [w.lower() for w in raw]
    things |= {f"{a} {b}" for a, b in zip(low, low[1:])}
    return [f" {t} {k}]" for t in things for k in kinds]


def ask_ok(ask_text, forms):
    """strict ask guard: ask_text (what follows "[tiny:" so far) must start an allowed ask."""
    return any(f.startswith(ask_text) for f in forms)


_PART = re.compile(r"^ ?[A-Za-z\-]*( [A-Za-z\-]+){0,4} ?$")


def ask_shape_ok(ask_text, kinds):
    """light ask guard: only letters, at most 5 words, and ] only right after "thing kind"
    with a kind tiny knows. The thing itself is left to the talker (and the name snap)."""
    if "]" in ask_text:
        if not ask_text.endswith("]") or ask_text.count("]") > 1:
            return False
        words = ask_text[:-1].split()
        return any(len(words) > len(k.split()) and " ".join(words[-len(k.split()):]).lower() == k
                   and len(words) - len(k.split()) <= 2 for k in kinds)
    return bool(_PART.match(ask_text))
